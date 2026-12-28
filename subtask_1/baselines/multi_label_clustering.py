from WordTransformer import WordTransformer, InputExample
import argparse
from collections import defaultdict  # [MOD] per raggruppare i vettori per cluster
from sklearn.cluster import AgglomerativeClustering
import numpy as np
from pathlib import Path
import json
import torch  # [MOD] per rilevare cuda / mps / cpu
import zipfile


def cluster_vectors(
    vectors: np.ndarray,
    cosine_distance_threshold: float,
) -> np.ndarray:

    # AgglomerativeClustering requires at least 2 samples
    if len(vectors) == 1:
        return np.array([0])

    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=cosine_distance_threshold,
        compute_full_tree=True,
    )

    return clustering.fit_predict(vectors)

# fatta da gemini
# modifica: una volta assegnati i cluster, calcola i centroidi e assegna etichette multi-label basate sulla similarità coseno con i centroidi 
# parametri: min_sim (similarità minima per etichette secondarie), 
# margin (gap massimo consentito dalla migliore similarità del centroide), 
# max_labels (numero massimo di etichette per uso)
# treshold (fissa a 0.32)

def assign_multilabel_labels(
    vectors: np.ndarray,
    primary_labels: np.ndarray,
    min_sim: float = 0.72, 
    margin: float = 0.08,
    max_labels: int = 3,
) -> list[list[int]]:

    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)
    norm_vectors = vectors / norms

    vecs_by_label = defaultdict(list)
    for idx, lbl in enumerate(primary_labels):
        vecs_by_label[int(lbl)].append(norm_vectors[idx])

    if len(vecs_by_label) < 2:
        return [[int(lbl)] for lbl in primary_labels]

    label_ids = sorted(vecs_by_label.keys())
    centroids = []
    for lbl in label_ids:
        c = np.mean(vecs_by_label[lbl], axis=0)
        c_norm = np.linalg.norm(c)
        centroids.append(c / c_norm if c_norm > 1e-12 else c)
    centroid_matrix = np.stack(centroids)

    multilabel_predictions = []
    for idx, primary in enumerate(primary_labels):
        primary_int = int(primary)
        sims = centroid_matrix @ norm_vectors[idx]
        best_sim = float(np.max(sims))

        labels = [primary_int]
        ranked = sorted(zip(label_ids, sims.tolist()), key=lambda x: -x[1])
        for lbl, sim in ranked:
            if lbl != primary_int and sim >= min_sim and (best_sim - sim) <= margin:
                labels.append(lbl)
            if len(labels) >= max_labels:
                break

        multilabel_predictions.append(sorted(set(labels)))

    return multilabel_predictions



def process_language(
    usages_file: Path,
    output_file: Path,
    model: WordTransformer,
    threshold: float,
    min_sim: float = 0.72,
    margin: float = 0.08,
    max_labels: int = 3,
) -> None:

    word2data = {}

    # Load usages
    with open(usages_file, encoding="utf-8") as f:
        for line in f:
            line = json.loads(line)

            word = line["word"]

            if word not in word2data:
                word2data[word] = {}

            word2data[word][line["sentence_id"]] = {
                "text": line["text"],
                "start": int(line["start"]),
                "end": int(line["end"]),
            }

    word2labels = {}

    # Generate embeddings and cluster usages
    for word in word2data:

        word2labels[word] = {}

        ids = list(word2data[word].keys())

        examples = [
            InputExample(
                texts=word2data[word][k]["text"],
                positions=[
                    word2data[word][k]["start"],
                    word2data[word][k]["end"],
                ],
            )
            for k in ids
        ]

        vectors = model.encode(examples)

        labels = cluster_vectors(vectors, threshold)
        ml_labels = assign_multilabel_labels(  # [MOD]
            vectors,
            labels,
            min_sim=min_sim,
            margin=margin,
            max_labels=max_labels,
        )

        for i, sentence_id in enumerate(ids):
            word2labels[word][sentence_id] = ml_labels[i]  

    # Save predictions
    with open(output_file, "w", encoding="utf-8") as f:
        for word in word2data:
            for sentence_id in word2data[word]:

                prediction = {
                    "word": word,
                    "sentence_id": sentence_id,
                    "label": word2labels[word][sentence_id], 
                }

                f.write(json.dumps(prediction, ensure_ascii=False) + "\n")


def main() -> None:

    parser = argparse.ArgumentParser(
        description="XL-LEXEME Multi-Label for Subtask 1 (Multilingual)"  
    )

    parser.add_argument(
        "--input_folder",
        type=Path,
        required=True,
        help="Root folder containing language subfolders",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.32,
        help="Clustering threshold",
    )

   
    parser.add_argument(
        "--min_sim",
        type=float,
        default=0.72,
        help="Minimum cosine similarity to centroid for secondary labels",
    )

    parser.add_argument(
        "--margin",
        type=float,
        default=0.08,
        help="Max allowed gap from best centroid similarity",
    )

    parser.add_argument(
        "--max_labels",
        type=int,
        default=3,
        help="Maximum number of labels per usage",
    )

    parser.add_argument(
        "--output_path",
        type=Path,
        default=Path("mfs.zip"),  
        help="Output ZIP archive path",
    )

    args = parser.parse_args()

   
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    model = WordTransformer("pierluigic/xl-lexeme", device=device)  # [MOD]

    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(
        args.output_path, "w", zipfile.ZIP_DEFLATED
    ) as zipf:

        for language_folder in sorted(args.input_folder.iterdir()):

            if not language_folder.is_dir():
                continue

            language = language_folder.name
            usages_file = language_folder / "usages.jsonl"

            if not usages_file.exists():
                print(f"Skipping {language}: usages.jsonl not found")
                continue

            print(f"Processing {language}...")

            word2data = {}

            with open(usages_file, encoding="utf-8") as f:
                for line in f:
                    line = json.loads(line)
                    word = line["word"]

                    if word not in word2data:
                        word2data[word] = {}

                    word2data[word][line["sentence_id"]] = {
                        "text": line["text"],
                        "start": int(line["start"]),
                        "end": int(line["end"]),
                    }

            predictions = []

            for word, usages in word2data.items():

                ids = list(usages.keys())

                examples = [
                    InputExample(
                        texts=usages[k]["text"],
                        positions=[
                            usages[k]["start"],
                            usages[k]["end"],
                        ],
                    )
                    for k in ids
                ]

                vectors = model.encode(examples)

                labels = (
                    cluster_vectors(vectors, args.threshold)
                    if len(vectors) > 1
                    else np.array([0])
                )

                # [MOD] Espansione multi-label prima di scrivere le predizioni
                ml_labels = assign_multilabel_labels(
                    vectors,
                    labels,
                    min_sim=args.min_sim,
                    margin=args.margin,
                    max_labels=args.max_labels,
                )

                for sentence_id, label_list in zip(ids, ml_labels):  
                    predictions.append(
                        json.dumps(
                            {
                                "word": word,
                                "sentence_id": sentence_id,
                                "label": label_list,  
                            },
                            ensure_ascii=False,
                        )
                    )

            output_name = f"{language}_subtask1.jsonl"

            zipf.writestr(
                output_name,
                "\n".join(predictions) + "\n" if predictions else "",
            )

            print(f"Added {output_name} to archive")

    print(f"\nArchive saved to: {args.output_path}")


if __name__ == "__main__":
    main()

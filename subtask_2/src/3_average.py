import argparse
import json
import math
from pathlib import Path

from data import COMPETITION_DIR, PROJECT_DIR, find_languages, load_labels, load_usages, read_jsonl
from evaluate import score, write_submission

RUNS = ["gemma-4-12B-it_english", "gemma-4-12B-it_compare", "gemma-4-12B-it_compare_strict"]


def logit(p):
    p = min(max(p, 1e-7), 1 - 1e-7)
    return math.log(p / (1 - p))


def average(probabilities):
    mean = sum(logit(p) for p in probabilities) / len(probabilities)
    return 1 / (1 + math.exp(-mean))


def main():
    parser = argparse.ArgumentParser(description="Average the probabilities of several runs")
    parser.add_argument("--input", type=Path, default=COMPETITION_DIR, help="folder with SV/, EN/, ...")
    parser.add_argument("--runs", nargs="+", default=RUNS, help="folders in runs/")
    parser.add_argument("--threshold", type=float, default=0.5, help="answer 1 from this probability up")
    parser.add_argument("--name", default="average", help="name of the folder in runs/")
    args = parser.parse_args()

    out_dir = PROJECT_DIR / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    scores = {}
    predictions_by_language = {}

    for language_dir in find_languages(args.input):
        language = language_dir.name
        usages = load_usages(language_dir)
        tables = []
        for run in args.runs:
            rows = read_jsonl(PROJECT_DIR / "runs" / run / f"{language}_probabilities.jsonl")
            tables.append({(row["word"], row["sentence_id"]): row["probability"] for row in rows})

        probabilities = [average([table[(usage.word, usage.sentence_id)] for table in tables]) for usage in usages]
        predictions = [int(p >= args.threshold) for p in probabilities]
        predictions_by_language[language] = (usages, predictions)

        with open(out_dir / f"{language}_probabilities.jsonl", "w", encoding="utf-8") as f:
            for usage, p in zip(usages, probabilities):
                row = {"word": usage.word, "sentence_id": usage.sentence_id, "probability": p}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(f"\n{language}: {len(usages)} usages, {sum(predictions) / len(predictions):.0%} YES")
        labels = load_labels(language_dir)
        if labels is not None:
            scores[language] = score(usages, predictions, labels)

    results = {"runs": args.runs, "threshold": args.threshold, "scores": scores}
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_submission(out_dir / "submission.zip", predictions_by_language)
    print(f"\nSaved in {out_dir}")


if __name__ == "__main__":
    main()

import argparse
import json
import time
from pathlib import Path

import torch

from data import COMPETITION_DIR, PROJECT_DIR, find_languages, load_labels, load_usages, load_word_info, read_jsonl
from evaluate import score, write_submission
from model import PROMPTS, answer_prompt, load_model, write_notes, yes_probabilities


def finished_probabilities(path, usages):
    if not path.is_file():
        return None
    rows = read_jsonl(path)
    if [(row["word"], row["sentence_id"]) for row in rows] != [(u.word, u.sentence_id) for u in usages]:
        return None
    return [row["probability"] for row in rows]


def main():
    parser = argparse.ArgumentParser(description="SemEval-2027 Task 3, Subtask 2")
    parser.add_argument("--input", type=Path, default=COMPETITION_DIR, help="folder with SV/, EN/, ...")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--prompt", choices=PROMPTS, default="official")
    parser.add_argument("--english", action="store_true", help="use the English definitions")
    parser.add_argument("--threshold", type=float, default=0.5, help="answer 1 from this probability up")
    parser.add_argument("--batch-size", type=int, default=16, help="lower it if the GPU runs out of memory")
    parser.add_argument("--limit", type=int, help="use about this many usages per language, for a quick check")
    parser.add_argument("--resume", action="store_true", help="keep the languages already finished in this folder")
    parser.add_argument("--name", help="name of the folder in runs/ (default: model and prompt)")
    args = parser.parse_args()

    languages = find_languages(args.input)
    if not languages:
        parser.error(f"no language folder with usages.jsonl and definitions.jsonl in {args.input}")

    if args.english or args.prompt in ("english", "meanings"):
        for folder in languages:
            if {usage.word for usage in load_usages(folder)} - set(load_word_info(folder.name)):
                parser.error(f"some {folder.name} words are not prepared: run 1_prepare.py first")

    model_name = args.model.split("/")[-1]
    name = args.name or f"{model_name}_{args.prompt}" + ("_en" if args.english else "") + ("_quick" if args.limit else "")
    out_dir = PROJECT_DIR / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model}...")
    tokenizer, model = load_model(args.model)

    scores = {}
    predictions_by_language = {}
    resumed = []
    usage_count = note_tokens = 0
    note_seconds = answer_seconds = 0.0
    start_time = time.perf_counter()

    for language_dir in languages:
        language = language_dir.name
        usages = load_usages(language_dir)
        if args.limit:
            usages = usages[:: max(1, len(usages) // args.limit)]
        if args.english:
            for usage in usages:
                usage.definition = usage.english_definition
        print(f"\n{language}: {len(usages)} usages")

        path = out_dir / f"{language}_probabilities.jsonl"
        probabilities = finished_probabilities(path, usages) if args.resume else None
        if probabilities is not None:
            print("  already done")
            resumed.append(language)
        else:
            questions = [PROMPTS[args.prompt](usage) for usage in usages]
            notes = [""] * len(usages)
            if args.prompt.startswith("compare"):
                step_start = time.perf_counter()
                notes, token_count = write_notes(tokenizer, model, questions, args.batch_size)
                note_seconds += time.perf_counter() - step_start
                note_tokens += token_count
                questions = [answer_prompt(usage, note) for usage, note in zip(usages, notes)]
            step_start = time.perf_counter()
            probabilities = yes_probabilities(tokenizer, model, questions, args.batch_size)
            answer_seconds += time.perf_counter() - step_start
            usage_count += len(usages)

            # written under another name first, so a crash never leaves half a file
            unfinished = path.with_suffix(".tmp")
            with open(unfinished, "w", encoding="utf-8") as f:
                for usage, p, note in zip(usages, probabilities, notes):
                    row = {"word": usage.word, "sentence_id": usage.sentence_id, "probability": p, "note": note}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            unfinished.replace(path)

        predictions = [int(p >= args.threshold) for p in probabilities]
        predictions_by_language[language] = (usages, predictions)
        labels = load_labels(language_dir)
        if labels is not None:
            scores[language] = score(usages, predictions, labels)

    results = {
        "model": args.model,
        "prompt": args.prompt,
        "english": args.english,
        "threshold": args.threshold,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "resumed_languages": resumed,
        "scores": scores,
        "seconds": round(time.perf_counter() - start_time, 1),
        "answer_usages_per_second": round(usage_count / answer_seconds, 1) if answer_seconds else None,
        "note_tokens_per_second": round(note_tokens / note_seconds, 1) if note_seconds else None,
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    if not args.limit:
        write_submission(out_dir / "submission.zip", predictions_by_language)
    print(f"\n{results['seconds']} s, {results['peak_gpu_memory_gb']} GB of GPU memory. Saved in {out_dir}")


if __name__ == "__main__":
    main()

import argparse
import json
import time
from pathlib import Path

import torch

from data import find_languages, load_labels, load_usages
from evaluate import score, write_submission
from model import PROMPTS, answer_prompt, load_model, write_notes, yes_probabilities

PROJECT_DIR = Path(__file__).resolve().parent
COMPETITION_DIR = PROJECT_DIR.parent / "competition"


def main():
    parser = argparse.ArgumentParser(description="SemEval-2027 Task 3, Subtask 2")
    parser.add_argument("--input", type=Path, default=COMPETITION_DIR, help="folder with SV/, EN/, ...")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--prompt", choices=PROMPTS, default="official")
    parser.add_argument("--threshold", type=float, default=0.5, help="answer 1 from this probability up")
    parser.add_argument("--batch-size", type=int, default=16, help="lower it if the GPU runs out of memory")
    parser.add_argument("--limit", type=int, help="use about this many usages per language, for a quick check")
    parser.add_argument("--name", help="name of the folder in runs/ (default: model and prompt)")
    args = parser.parse_args()

    languages = find_languages(args.input)
    if not languages:
        parser.error(f"no language folder with usages.jsonl and definitions.jsonl in {args.input}")

    model_name = args.model.split("/")[-1]
    name = args.name or f"{model_name}_{args.prompt}" + ("_quick" if args.limit else "")
    out_dir = PROJECT_DIR / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model}...")
    tokenizer, model = load_model(args.model)

    scores = {}
    predictions_by_language = {}
    usage_count = note_tokens = 0
    note_seconds = answer_seconds = 0.0
    start_time = time.perf_counter()

    for language_dir in languages:
        language = language_dir.name
        usages = load_usages(language_dir)
        if args.limit:
            usages = usages[:: max(1, len(usages) // args.limit)]
        print(f"\n{language}: {len(usages)} usages")

        questions = [PROMPTS[args.prompt](usage) for usage in usages]
        notes = [""] * len(usages)
        if args.prompt == "compare":
            step_start = time.perf_counter()
            notes, token_count = write_notes(tokenizer, model, questions, args.batch_size)
            note_seconds += time.perf_counter() - step_start
            note_tokens += token_count
            questions = [answer_prompt(usage, note) for usage, note in zip(usages, notes)]
        step_start = time.perf_counter()
        probabilities = yes_probabilities(tokenizer, model, questions, args.batch_size)
        answer_seconds += time.perf_counter() - step_start
        usage_count += len(usages)
        predictions = [int(p >= args.threshold) for p in probabilities]
        predictions_by_language[language] = (usages, predictions)

        with open(out_dir / f"{language}_probabilities.jsonl", "w", encoding="utf-8") as f:
            for usage, p, note in zip(usages, probabilities, notes):
                row = {"word": usage.word, "sentence_id": usage.sentence_id, "probability": p, "note": note}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        labels = load_labels(language_dir)
        if labels is not None:
            scores[language] = score(usages, predictions, labels)

    results = {
        "model": args.model,
        "prompt": args.prompt,
        "threshold": args.threshold,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "scores": scores,
        "seconds": round(time.perf_counter() - start_time, 1),
        "answer_usages_per_second": round(usage_count / answer_seconds, 1),
        "note_tokens_per_second": round(note_tokens / note_seconds, 1) if note_seconds else None,
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    if not args.limit:
        write_submission(out_dir / "submission.zip", predictions_by_language)
    print(f"\n{results['seconds']} s, {results['peak_gpu_memory_gb']} GB of GPU memory. Saved in {out_dir}")


if __name__ == "__main__":
    main()

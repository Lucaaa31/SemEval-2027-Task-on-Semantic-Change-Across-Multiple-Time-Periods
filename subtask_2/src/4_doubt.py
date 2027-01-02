import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data import (
    COMPETITION_DIR,
    LANGUAGES,
    PROJECT_DIR,
    find_languages,
    load_labels,
    load_usages,
    read_jsonl,
)
from evaluate import score, write_submission
from openrouter import Stopped, ask, check_setup


def doubt_prompt(language, usages):
    sentences = "\n".join(f"{i}. {usage.marked_sentence}" for i, usage in enumerate(usages, 1))
    return (
        f'{language} word: "{usages[0].word}"\nDefinition: {usages[0].definition}\n\n'
        "A system decided that in every sentence below, the word marked with <target> has the meaning "
        "in the definition. The system says yes too easily. It may have missed a nuance: another sense "
        "of the word, or a condition in the definition that the sentence does not meet. "
        "For each sentence, look for such a nuance, and give the probability from 0 to 100 that the system "
        "is WRONG. Use a low number when you find no concrete reason to doubt.\n\n"
        f"{sentences}\n\n"
        'Answer only with JSON, one entry per sentence number: {"1": 0-100, "2": 0-100, ...}'
    )


def make_batches(usages, size):
    by_word = {}
    for usage in usages:
        by_word.setdefault(usage.word, []).append(usage)
    batches = []
    for group in by_word.values():
        random.Random(3).shuffle(group)
        batches += [group[i : i + size] for i in range(0, len(group), size)]
    return batches


def load_doubts(path):
    if not path.is_file():
        return {}
    return {(row["word"], row["sentence_id"]): row["wrong"] for row in read_jsonl(path)}


def doubt(model, language, batches, path):
    def ask_batch(batch):
        def read_answer(answer):
            values = [float(answer[str(i)]) / 100 for i in range(1, len(batch) + 1)]
            if not all(0 <= value <= 1 for value in values):
                raise ValueError("a probability is not between 0 and 100")
            return values

        return ask(model, doubt_prompt(language, batch), "medium", read_answer)

    pool = ThreadPoolExecutor(4)
    try:
        for i, (batch, values) in enumerate(zip(batches, pool.map(ask_batch, batches)), 1):
            with open(path, "a", encoding="utf-8") as f:
                for usage, value in zip(batch, values):
                    row = {"word": usage.word, "sentence_id": usage.sentence_id, "wrong": value}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  {i}/{len(batches)} {batch[0].word}", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)


def main():
    parser = argparse.ArgumentParser(description="Let a larger model doubt every YES of a run")
    parser.add_argument("--input", type=Path, default=COMPETITION_DIR, help="folder with SV/, EN/, ...")
    parser.add_argument("--run", default="average", help="folder in runs/ with the answers to check")
    parser.add_argument("--model", default="z-ai/glm-5.3:free", help="a free model on OpenRouter")
    parser.add_argument("--batch-size", type=int, default=20, help="sentences in each request")
    parser.add_argument("--name", help="name of the folder in runs/ (default: the run and _doubt)")
    args = parser.parse_args()
    check_setup(parser, args.model)

    out_dir = PROJECT_DIR / "runs" / (args.name or f"{args.run}_doubt")
    out_dir.mkdir(parents=True, exist_ok=True)
    scores = {}
    predictions_by_language = {}

    for language_dir in find_languages(args.input):
        language = language_dir.name
        usages = load_usages(language_dir)
        rows = read_jsonl(PROJECT_DIR / "runs" / args.run / f"{language}_probabilities.jsonl")
        yes = {(row["word"], row["sentence_id"]) for row in rows if row["probability"] >= 0.5}
        path = out_dir / f"{language}_doubts.jsonl"
        doubts = load_doubts(path)

        batches = make_batches([u for u in usages if (u.word, u.sentence_id) in yes], args.batch_size)
        batches = [[u for u in batch if (u.word, u.sentence_id) not in doubts] for batch in batches]
        batches = [batch for batch in batches if batch]
        print(f"\n{language}: {len(yes)} YES answers, {len(batches)} requests to do")
        try:
            doubt(args.model, LANGUAGES[language], batches, path)
        except Stopped as error:
            raise SystemExit(f"Stopped: {error}\nThe answers so far are saved. Run it again later to continue.")

        doubts = load_doubts(path)
        predictions = [
            int((u.word, u.sentence_id) in yes and doubts[(u.word, u.sentence_id)] < 0.5) for u in usages
        ]
        predictions_by_language[language] = (usages, predictions)
        print(f"{language}: YES from {len(yes) / len(usages):.0%} to {sum(predictions) / len(usages):.0%}")
        labels = load_labels(language_dir)
        if labels is not None:
            scores[language] = score(usages, predictions, labels)

    results = {"run": args.run, "model": args.model, "batch_size": args.batch_size, "scores": scores}
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_submission(out_dir / "submission.zip", predictions_by_language)
    print(f"\nSaved in {out_dir}")


if __name__ == "__main__":
    main()

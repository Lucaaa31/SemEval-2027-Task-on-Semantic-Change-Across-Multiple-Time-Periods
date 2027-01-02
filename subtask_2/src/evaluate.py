import json
import zipfile

from sklearn.metrics import f1_score


def score(usages, predictions, labels):
    by_word = {}
    for usage, prediction in zip(usages, predictions):
        gold = labels[(usage.word, usage.sentence_id)]
        by_word.setdefault(usage.word, []).append((gold, prediction))

    print(f"\n{'word':<12}{'usages':>7}{'gold 1s':>9}{'pred 1s':>9}{'F1 of 0':>9}{'F1 of 1':>9}{'macro-F1':>10}")
    word_scores = []
    for word, pairs in sorted(by_word.items()):
        gold = [g for g, _ in pairs]
        predicted = [p for _, p in pairs]
        f1_no, f1_yes = f1_score(gold, predicted, labels=[0, 1], average=None, zero_division=0)
        macro_f1 = f1_score(gold, predicted, average="macro")
        word_scores.append(macro_f1)
        print(
            f"{word:<12}{len(pairs):>7}{sum(gold) / len(gold):>9.0%}{sum(predicted) / len(predicted):>9.0%}"
            f"{f1_no:>9.3f}{f1_yes:>9.3f}{macro_f1:>10.3f}"
        )

    result = float(sum(word_scores) / len(word_scores))
    print(f"\nScore (average over words): {result:.4f}")
    return result


def write_submission(path, predictions_by_language):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for language, (usages, predictions) in predictions_by_language.items():
            rows = [
                {"word": usage.word, "sentence_id": usage.sentence_id, "label": prediction}
                for usage, prediction in zip(usages, predictions)
            ]
            lines = [json.dumps(row, ensure_ascii=False) for row in rows]
            zip_file.writestr(f"{language}_subtask2.jsonl", "\n".join(lines) + "\n")

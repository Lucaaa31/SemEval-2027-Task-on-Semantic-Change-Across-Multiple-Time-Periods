# Subtask 2

Given a word and the definition of one of its senses, label each usage 1 if it expresses that sense, 0 if it does not. The score is the macro F1 over the two classes, averaged over the words.

Keep the work for this subtask in this folder. `competition/` is shared: do not edit it.

## Data

In `competition/SV/` (Swedish, 10 development words, 1983 usages). Records are matched on `word` and `sentence_id`.

| File | Content |
|---|---|
| `usages.jsonl` | input: sentence, position of the target word (`start`, `end`), year, period |
| `definitions.jsonl` | input: the target definition of each word |
| `subtask2.jsonl` | gold labels, 0 or 1 |
| `senses_count.tsv` | usages with label 1, by word and period |

The test also covers English, Italian, Spanish, Dutch and Russian, which have no development data here.

## Baseline

A language model (Llama 3 8B Instruct) asked about each usage. It needs `transformers`, a GPU and access to the model on Hugging Face. From the root of the repository:

```bash
python competition/baselines/subtask_2/run_llm_baseline.py --input_folder competition --batch_size 16 --output_path llama3-subtask2.zip
```

## Submission and evaluation

A ZIP with one `<LANG>_subtask2.jsonl` per language, at its root and not in a subfolder. One line per usage:

```json
{"word": "motiv", "sentence_id": "...", "label": 1}
```

- `label` is the number 0 or 1, not `true` or `false`.
- Every usage needs exactly one prediction: a missing, repeated or unknown one makes the whole language fail.

```bash
(cd competition && zip -r ../data.zip SV -x '*/.*')
python competition/evaluation/evaluation.py llama3-subtask2.zip data.zip -o evaluation_results.json
```

The evaluator does not stop on errors: check the `errors` field of `evaluation_results.json`.

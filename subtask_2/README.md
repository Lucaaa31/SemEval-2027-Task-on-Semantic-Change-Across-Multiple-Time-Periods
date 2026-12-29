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

## Our system

For each sentence, ask Qwen3-8B whether the target word has the meaning given in the definition.
The score is the macro-F1 of each word, averaged over the words.

| File | What it does |
|---|---|
| `data.py` | Reads the sentences, definitions and labels |
| `model.py` | Builds the question, loads the model, compares YES with NO |
| `evaluate.py` | Computes the score and writes the submission ZIP |
| `run.py` | Runs the steps above in order |

### Run

From `subtask_2/`:

```bash
uv run python run.py --limit 50             # quick check
uv run python run.py                        # official prompt
uv run python run.py --prompt marked        # shows the target word
uv run python run.py --prompt marked_year   # shows the target word and the year
```

Each run saves its probabilities, scores, running time and `submission.zip` in `runs/<name>/`.

### Results on the development data (Swedish, 10 words)

| Model | Run | Score | Time |
| --- |---|---|---|
| - | Always 0 | 0.3613 | |
| - | Always 1 | 0.2358 | |
| - | Random | 0.4357 | |
| Qwen3-8B | Official prompt | 0.5386 | 61.7 |
| Qwen3-8B | Marked prompt | 0.5427 | 68.7 |
| Qwen3-8B | Marked prompt with the year | 0.5402 | 73.7 |
| Qwen3-14B | Marked prompt | 0.5942 | 142.8 |
| Qwen3-14B | Marked prompt with the year | 0.5794 | 145.2 |
| Gemma-4-12B-it | Marked prompt | 0.5936 | 133.0 |


### Next steps

Add one at a time, and keep it only if the score improves.

1. Tune the threshold, leaving one word out each time, and use it on the test data
2. Sense cards: let the model describe the meaning before it judges the sentences
3. Judge 10 sentences together

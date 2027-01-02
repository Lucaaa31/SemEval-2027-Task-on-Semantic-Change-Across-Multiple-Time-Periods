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

Gemma-4-12B answers YES or NO for each sentence with three different prompts. We average the three answers, then GLM-5.3 looks for mistakes in every YES.

| Step | What it does | Output |
|---|---|---|
| `src/1_prepare.py` | GLM-5.3 translates each definition into English | `word_info/` |
| `src/2_run.py` | Gemma gives the probability of YES, once per prompt | `runs/<name>/<prompt>/` |
| `src/3_average.py` | Averages the three runs | `runs/<name>/average/` |
| `src/4_doubt.py` | GLM-5.3 checks every YES and can turn it into NO | `runs/<name>/doubt/` |

| Helper | What it does |
|---|---|
| `src/main.py` | Runs the four steps in order |
| `src/data.py` | Paths, sentences, definitions and labels |
| `src/model.py` | Prompts, loading the model, comparing YES with NO |
| `src/evaluate.py` | Score and submission ZIP |
| `src/openrouter.py` | Requests to GLM-5.3, free models only |
| `src/rescore.py` | Scores a finished run with another threshold |

### Setup

Steps 1 and 4 need `OPENROUTER_API_KEY=...` in `subtask_2/.env`. Step 2 needs a GPU with 12 GB of memory.

```bash
uv sync --extra gpu
```

### Run

From `subtask_2/`, all the steps:

```bash
uv run --env-file .env python src/main.py --input <folder>
```

`<folder>` contains `SV/`, `EN/`, ... Without `--input` it uses `competition/`. The submission is `runs/<folder name>/doubt/submission.zip`.

- If it stops, run the same command again: it skips what is done, and step 2 continues after the last finished language. Delete `runs/<folder name>/` to start over, and always after changing the data, a prompt or the model.
- Each step also runs alone: see `--help`.
- Without GLM-5.3 in step 4, submit the average with a higher threshold:

```bash
uv run python src/3_average.py --input <folder> --runs <name>/english <name>/compare <name>/compare_strict --threshold 0.99 --name <name>/average_099
```

### Single experiments

One model with one prompt, as in the table below:

```bash
uv run python src/2_run.py --model google/gemma-4-12B-it --prompt marked --batch-size 8
```

The results are in `runs/<model>_<prompt>/`. `--english` uses the English definitions and adds `_en` to the name. `--limit 50` is a quick check and adds `_quick`. To try another threshold on a finished run:

```bash
uv run python src/rescore.py gemma-4-12B-it_marked 0.9
```

### Results on the development data (Swedish, 10 words)

Held-out: the threshold is tuned on nine words and applied to the tenth.

| Model | Run | Score at 0.5 | Held-out | Time (s) |
|---|---|---|---|---|
| - | Always 0 | 0.361 | | |
| - | Always 1 | 0.236 | | |
| - | Random | 0.436 | | |
| Qwen3-8B | `official` | 0.539 | | 62 |
| Qwen3-8B | `marked` | 0.543 | | 69 |
| Qwen3-8B | `marked_year` | 0.540 | | 74 |
| Qwen3-14B | `marked` | 0.594 | | 143 |
| Qwen3-14B | `marked_year` | 0.579 | | 145 |
| Qwen3-14B | `compare` | 0.496 | 0.547 | 1552 |
| Gemma-4-12B-it | `marked` | 0.594 | 0.629 | 133 |
| Gemma-4-12B-it | `english` | 0.622 | 0.674 | 119 |
| Gemma-4-12B-it | `meanings` | 0.547 | 0.602 | 262 |
| Gemma-4-12B-it | `compare` | 0.626 | 0.681 | 2058 |
| Gemma-4-12B-it | `compare_strict` | 0.635 | 0.688 | 1781 |
| Gemma-4-12B-it | `compare --english` | 0.611 | 0.684 | 1893 |
| Gemma-4-12B-it | `compare_strict --english` | 0.636 | 0.672 | 1753 |
| Gemma-4-12B-it | Average of `english`, `compare`, `compare_strict` | 0.655 | 0.726 | 3958 |
| + GLM-5.3 | Average, then doubt | **0.746** | | + 385 |

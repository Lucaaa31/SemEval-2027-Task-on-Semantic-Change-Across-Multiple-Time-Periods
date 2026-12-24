# SemEval-2027: Semantic Change Across Multiple Time Periods

Our work for the [shared task on Codabench](https://www.codabench.org/competitions/17510/). The organisers' description of the task is in [competition/README.md](competition/README.md).

- **Subtask 1**: group the usages of each word by sense, without a list of senses. Scored on the groups (1a) and on the change between periods (1b).
- **Subtask 2**: given the definition of one sense, say which usages express it.

## Structure

| Folder | Content |
|---|---|
| `competition/` | Material from the organisers, shared by both subtasks: Swedish development data (`SV/`), format examples (`submission/`), official evaluator (`evaluation/`) and baselines (`baselines/`). **Do not edit it.** |
| `subtask_1/` | Subtask 1: dataset construction, choice of the encoder, fine-tuning. Scores in [RESULTS.md](subtask_1/RESULTS.md). |
| `subtask_2/` | Subtask 2: start from [its README](subtask_2/README.md). |

## Branches

`main` holds what both groups share. Each group works on its own branch, `subtask_1` or `subtask_2`, inside its own folder.

```bash
git clone https://github.com/Lucaaa31/SemEval-2027-Task-on-Semantic-Change-Across-Multiple-Time-Periods.git
cd SemEval-2027-Task-on-Semantic-Change-Across-Multiple-Time-Periods
git switch subtask_2   # or subtask_1
```

## Evaluation

Run from the root of the repository. The evaluator needs `numpy scipy scikit-learn bcubed`.

```bash
# Development data as an archive: the gold for the evaluator
(cd competition && zip -r ../data.zip SV -x '*/.*')

# Example: the one-sense-per-word baseline of Subtask 1
python competition/baselines/subtask_1/run_monosemy_baseline.py --input_zip data.zip --output_path mfs.zip

# Score: submission first, then gold
python competition/evaluation/evaluation.py mfs.zip data.zip -o evaluation_results.json
```

The evaluator does not stop on errors: check the `errors` field of `evaluation_results.json`.

The generated training data of Subtask 1 is not in the repository, because it contains third-party texts whose licences are still being checked.

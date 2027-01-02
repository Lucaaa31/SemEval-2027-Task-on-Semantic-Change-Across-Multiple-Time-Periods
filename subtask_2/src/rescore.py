import sys

from data import COMPETITION_DIR, PROJECT_DIR, load_labels, load_usages, read_jsonl
from evaluate import score

name, threshold = sys.argv[1], float(sys.argv[2])
language_dir = COMPETITION_DIR / "SV"
rows = read_jsonl(PROJECT_DIR / "runs" / name / "SV_probabilities.jsonl")
predictions = [int(row["probability"] >= threshold) for row in rows]
score(load_usages(language_dir), predictions, load_labels(language_dir))
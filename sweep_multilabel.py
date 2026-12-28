import csv
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

#da modificare
REPO_ROOT = Path("/Users/emanueleantonini/SemEval-2027-Task-on-Semantic-Change-Across-Multiple-Time-Periods")
CLUSTER_SCRIPT = REPO_ROOT / "subtask_1/baselines/multi_label_clustering.py"
EVAL_SCRIPT = REPO_ROOT / "competition/evaluation/evaluation_exp.py"
INPUT_FOLDER = REPO_ROOT / "data_extracted"
GOLD_ZIP = REPO_ROOT / "data.zip"
OUT_ROOT = REPO_ROOT / "outputs/sweep"


GRID = {
    "threshold": [ 0.32],
    "min_sim": [ 0.70, 0.76],
    "margin": [0.05, 0.08],
    "max_labels": [3, 4 ],
}

OUT_ROOT.mkdir(parents=True, exist_ok=True)
summary_rows = []

keys = list(GRID.keys())
for values in itertools.product(*(GRID[k] for k in keys)):
    cfg = dict(zip(keys, values))
    run_name = (
        f"t{cfg['threshold']}_sim{cfg['min_sim']}"
        f"_m{cfg['margin']}_k{cfg['max_labels']}"
    )
    run_dir = OUT_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    zip_path = run_dir / "submission.zip"
    res_path = run_dir / "results.json"

    subprocess.run(
        [
            sys.executable,
            str(CLUSTER_SCRIPT),
            "--input_folder", str(INPUT_FOLDER),
            "--threshold", str(cfg["threshold"]),
            "--min_sim", str(cfg["min_sim"]),
            "--margin", str(cfg["margin"]),
            "--max_labels", str(cfg["max_labels"]),
            "--output_path", str(zip_path),
        ],
        check=True,
    )

    env = dict(os.environ, PYTHONPATH=str(EVAL_SCRIPT.parent))
    subprocess.run(
        [
            sys.executable,
            str(EVAL_SCRIPT),
            str(zip_path),
            str(GOLD_ZIP),
            "--alpha", "0.0",
            "--shrinkage", "0.0",
            "-o", str(res_path),
        ],
        env=env,
        check=True,
    )

    data = json.loads(res_path.read_text(encoding="utf-8"))
    avg_1a = data.get("results", {}).get("subtask1a", {}).get("average", {})
    avg_1b = data.get("results", {}).get("subtask1b", {}).get("average")

    fcubed = avg_1a.get("fcubed")
    rho = avg_1b if isinstance(avg_1b, (int, float)) else None
    score = (
        0.5 * (fcubed + rho)
        if isinstance(fcubed, (int, float)) and isinstance(rho, (int, float))
        else None
    )

    summary_rows.append({
        "run": run_name,
        "parameters": ", ".join(f"{k}={v}" for k, v in cfg.items()),
        **cfg,
        "precision": avg_1a.get("precision"),
        "recall": avg_1a.get("recall"),
        "fcubed": fcubed,
        "spearman_rho": rho,
        "combined_score": score,
        "n_errors": len(data.get("errors", [])),
    })

csv_path = OUT_ROOT / "sweep_summary.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
    writer.writeheader()
    writer.writerows(summary_rows)

print(f"Salvato riepilogo in: {csv_path}")

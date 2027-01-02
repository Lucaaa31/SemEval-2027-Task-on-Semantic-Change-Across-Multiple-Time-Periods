import argparse
import subprocess
import sys
from pathlib import Path

from data import COMPETITION_DIR, PROJECT_DIR

MODEL = "google/gemma-4-12B-it"
PROMPTS = ["english", "compare", "compare_strict"]


def run_step(script, *options):
    print(f"\n=== {script} {' '.join(options)}", flush=True)
    result = subprocess.run([sys.executable, str(PROJECT_DIR / "src" / script), *options])
    if result.returncode != 0:
        raise SystemExit(f"\n{script} did not finish. Run the same command again to continue.")


def main():
    parser = argparse.ArgumentParser(description="Run the four steps in order")
    parser.add_argument("--input", type=Path, default=COMPETITION_DIR, help="folder with SV/, EN/, ...")
    parser.add_argument("--name", help="name of the folder in runs/ (default: the input folder)")
    args = parser.parse_args()

    folder = str(args.input.resolve())
    name = args.name or args.input.resolve().name
    runs = [f"{name}/{prompt}" for prompt in PROMPTS]

    run_step("1_prepare.py", "--input", folder)
    for prompt, run in zip(PROMPTS, runs):
        if (PROJECT_DIR / "runs" / run / "results.json").is_file():
            print(f"\n=== runs/{run} is already done")
            continue
        options = ["--input", folder, "--model", MODEL, "--prompt", prompt, "--batch-size", "8"]
        run_step("2_run.py", *options, "--name", run, "--resume")
    run_step("3_average.py", "--input", folder, "--runs", *runs, "--name", f"{name}/average")
    run_step("4_doubt.py", "--input", folder, "--run", f"{name}/average", "--name", f"{name}/doubt")
    print(f"\nSubmission: {PROJECT_DIR / 'runs' / name / 'doubt' / 'submission.zip'}")


if __name__ == "__main__":
    main()

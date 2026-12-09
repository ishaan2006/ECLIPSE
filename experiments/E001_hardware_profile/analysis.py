"""E001 has no analysis beyond reading raw/run*.json; results.csv is the table. This file prints it for review."""
import json
from pathlib import Path

EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent


def main():
    run_paths = sorted((EXPERIMENT_DIRECTORY / "raw").glob("run*.json"))
    if not run_paths:
        raise FileNotFoundError("no raw/run*.json files; run the commands in README.md first")
    runs = []
    for path in run_paths:
        with open(path, encoding="utf-8") as run_file:
            runs.append(json.load(run_file)["entries"])
    for key in runs[0]:
        values = [run[key] for run in runs]
        print(f"{key:16s} {values[0]:>10d} identical_across_runs={len(set(values)) == 1}")


if __name__ == "__main__":
    main()

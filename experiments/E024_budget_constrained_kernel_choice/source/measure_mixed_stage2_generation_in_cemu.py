"""P4-T11.4.4: run program S2MIX (E027 mix, 18 INT8 matrices) for 32 greedy tokens in headless CEmu-standin-rom.

Three positive runs on build/P4-T11.5.3 (63 AppVars plus S2GOLD). Each run must match the golden at all 32 steps.
Time is the runner's emulated clock (launch to finish), as in E021. Ratio against the S2FWD per-token median in E021.
Writes raw/mixed_stage2_generation_runs.json and appends metric rows to results.csv (E024). Labels: CEmu-standin-rom.
Build first: make -C calc/infer_stage2_mixed_forward (default 32 steps, bin/S2MIX.8xp).
"""

import csv
import json
import statistics
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIRECTORY = REPOSITORY_ROOT / "experiments/E024_budget_constrained_kernel_choice"
RAW_RUNS_PATH = EXPERIMENT_DIRECTORY / "raw/mixed_stage2_generation_runs.json"
RESULTS_CSV_PATH = EXPERIMENT_DIRECTORY / "results.csv"
E021_RESULTS_CSV_PATH = REPOSITORY_ROOT / "experiments/E021_stage2_ternary_inference/results.csv"
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/infer_stage2_mixed_forward/bin/S2MIX.8xp"
MIXED_APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P4-T11.5.3"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 7_200_000
POSITIVE_REPETITIONS = 3
ROM_LABEL = "CEmu-standin-rom"
TOKENS = 32
VARIANT_NAME = "mixed_int8_18_matrices_S2MIX"
METRIC_HEADER = ["experiment_id", "variant_name", "metric_name", "metric_unit", "value", "measurement_source", "repetitions",
                 "median", "min", "max", "iqr", "git_commit", "timestamp_utc"]


def s2fwd_per_token_median_milliseconds() -> float:
    with E021_RESULTS_CSV_PATH.open() as results_file:
        for row in csv.DictReader(results_file):
            if row["metric_name"] == "generation_emulated_milliseconds_per_token":
                return float(row["median"])
    raise KeyError("E021 per-token median not found")


def compute_interquartile_range(values: list) -> float:
    if len(values) < 2:
        return 0.0
    quartiles = statistics.quantiles(values, n=4, method="inclusive")
    return quartiles[2] - quartiles[0]


def main() -> None:
    git_commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPOSITORY_ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
    timestamp_utc = datetime.now(UTC).isoformat(timespec="seconds")
    runs = []
    for repetition in range(POSITIVE_REPETITIONS):
        result = run_calculator_program_in_cemu(
            STAND_IN_ROM_PATH, [PROGRAM_PATH], LAUNCH_PROGRAM_KEY_SEQUENCE,
            work_directory=EXPERIMENT_DIRECTORY / f"work_mixed_{repetition}", rom_label=ROM_LABEL,
            max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
            archive_files_to_send=sorted(MIXED_APPVAR_DIRECTORY.glob("*.8xv")))
        if result["run_status"] != "COMPLETE":
            raise RuntimeError(f"mixed run {repetition} did not complete: {result}")
        runs.append(result)
    RAW_RUNS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RAW_RUNS_PATH.write_text(json.dumps({"positive": runs}, indent=1, sort_keys=True))

    emulated_milliseconds = [run["emulated_milliseconds_at_finish"] - run["emulated_milliseconds_at_launch"]
                             for run in runs]
    per_token = [value / TOKENS for value in emulated_milliseconds]
    ratio_values = [value / s2fwd_per_token_median_milliseconds() for value in per_token]
    metric_rows = [
        ("hash_mismatches_32_steps", "count", [run["entries"]["hash_mism"] for run in runs]),
        ("token_mismatches_32_steps", "count", [run["entries"]["token_mism"] for run in runs]),
        ("generation_emulated_milliseconds_32_tokens", "ms", emulated_milliseconds),
        ("generation_emulated_milliseconds_per_token", "ms", per_token),
        ("whole_token_ratio_vs_s2fwd_per_token_median", "ratio", ratio_values),
    ]
    with RESULTS_CSV_PATH.open("a", newline="") as results_file:
        writer = csv.writer(results_file)
        for metric_name, metric_unit, values in metric_rows:
            writer.writerow(["E024", VARIANT_NAME, metric_name, metric_unit, values[0], ROM_LABEL, len(values),
                             statistics.median(values), min(values), max(values), compute_interquartile_range(values),
                             git_commit, timestamp_utc])
    for metric_name, _, values in metric_rows:
        print(metric_name, values)


if __name__ == "__main__":
    main()

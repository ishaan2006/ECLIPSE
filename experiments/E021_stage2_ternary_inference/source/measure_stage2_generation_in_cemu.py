"""E021: run program S2FWD (32 greedy tokens from BOS) in headless CEmu-standin-rom.

Positive set (build/P5-T01.4): three runs. Negative control (build/P5-T01.4.3-negative): one run.
Writes runs.json (raw result blocks and emulator times) and results.csv (one row per metric, see analysis.py).
Labels: [CEmu-standin-rom]. Time is the runner's emulated clock (launch to finish); Timer 2 is not used (it wraps).
"""

import json
import statistics
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIRECTORY = REPOSITORY_ROOT / "experiments/E021_stage2_ternary_inference"
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/infer_stage2_forward/bin/S2FWD.8xp"
POSITIVE_APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.4"
NEGATIVE_APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.4.3-negative"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 7_200_000
POSITIVE_REPETITIONS = 3
ROM_LABEL = "CEmu-standin-rom"
CPU_CLOCK_HZ = 48_000_000
METRIC_ROWS_HEADER = ("experiment_id,variant_name,metric_name,metric_unit,value,measurement_source,repetitions,median,min,max,"
                      "iqr,git_commit,timestamp_utc")


def run_once_and_return_result(appvar_directory: Path, work_directory: Path) -> dict:
    return run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=work_directory,
        rom_label=ROM_LABEL,
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=sorted(appvar_directory.glob("*.8xv")),
    )


def compute_interquartile_range(values: list) -> float:
    if len(values) < 2:
        return 0.0
    quartiles = statistics.quantiles(values, n=4, method="inclusive")
    return quartiles[2] - quartiles[0]


def main() -> None:
    git_commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPOSITORY_ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
    timestamp_utc = datetime.now(UTC).isoformat(timespec="seconds")
    positive_runs = []
    for repetition in range(POSITIVE_REPETITIONS):
        result = run_once_and_return_result(POSITIVE_APPVAR_DIRECTORY, EXPERIMENT_DIRECTORY / f"work_positive_{repetition}")
        if result["run_status"] != "COMPLETE":
            raise RuntimeError(f"positive run {repetition} did not complete: {result}")
        positive_runs.append(result)
    negative_result = run_once_and_return_result(NEGATIVE_APPVAR_DIRECTORY, EXPERIMENT_DIRECTORY / "work_negative")
    if negative_result["run_status"] != "COMPLETE":
        raise RuntimeError(f"negative control did not complete: {negative_result}")

    (EXPERIMENT_DIRECTORY / "runs.json").write_text(json.dumps(
        {"positive": positive_runs, "negative_control": negative_result}, indent=1, sort_keys=True))

    emulated_milliseconds = [run["emulated_milliseconds_at_finish"] - run["emulated_milliseconds_at_launch"]
                             for run in positive_runs]
    rows = []

    def add_row(metric_name: str, metric_unit: str, values: list, source_label: str, variant_name: str) -> None:
        rows.append(",".join(str(field) for field in (
            "E021", variant_name, metric_name, metric_unit, values[0], source_label, len(values),
            statistics.median(values), min(values), max(values), compute_interquartile_range(values),
            git_commit, timestamp_utc)))

    add_row("hash_mismatches_32_steps", "count", [run["entries"]["hash_mism"] for run in positive_runs], ROM_LABEL,
            "positive_build_P5-T01.4")
    add_row("token_mismatches_32_steps", "count", [run["entries"]["token_mism"] for run in positive_runs], ROM_LABEL,
            "positive_build_P5-T01.4")
    add_row("generation_emulated_milliseconds_32_tokens", "ms", emulated_milliseconds, ROM_LABEL,
            "positive_build_P5-T01.4")
    add_row("generation_emulated_milliseconds_per_token", "ms", [value / 32 for value in emulated_milliseconds],
            ROM_LABEL, "positive_build_P5-T01.4")
    add_row("negative_control_hash_mismatches", "count", [negative_result["entries"]["hash_mism"]], ROM_LABEL,
            "negative_flip_ECSW00")
    add_row("negative_control_token_mismatches", "count", [negative_result["entries"]["token_mism"]], ROM_LABEL,
            "negative_flip_ECSW00")
    add_row("negative_control_first_mismatch_step", "step", [negative_result["entries"]["first_mism_step"]], ROM_LABEL,
            "negative_flip_ECSW00")
    (EXPERIMENT_DIRECTORY / "results.csv").write_text(METRIC_ROWS_HEADER + "\n" + "\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()

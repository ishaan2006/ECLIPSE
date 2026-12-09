"""E020 analysis: reads runs.json (from measure_forward_pass_ticks.py), writes results.csv, summary.md and a figure.

Ticks are 32768 Hz timer ticks. Time = ticks / 32768 seconds, so the result does not depend on the CPU clock.
Label: CEmu-standin-rom. Not a device number.
"""

import csv
import json
import statistics
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent
RUNS_JSON_PATH = EXPERIMENT_DIRECTORY / "runs.json"
RESULTS_CSV_PATH = EXPERIMENT_DIRECTORY / "results.csv"
SUMMARY_PATH = EXPERIMENT_DIRECTORY / "summary.md"
FIGURE_DIRECTORY = EXPERIMENT_DIRECTORY / "figures"
TIMER_TICKS_PER_SECOND = 32768
REPETITIONS_PER_RUN = 31


def ticks_to_milliseconds(ticks: float) -> float:
    return ticks * 1000.0 / TIMER_TICKS_PER_SECOND


def current_git_commit() -> str:
    completed = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
                               cwd=EXPERIMENT_DIRECTORY)
    return completed.stdout.strip()


def main() -> None:
    runs = json.loads(RUNS_JSON_PATH.read_text())
    if len(runs) < 1:
        raise ValueError("runs.json has no runs")
    commit = current_git_commit()
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    run_medians_ms = []
    for run in runs:
        entries = run["entries"]
        if entries["timing_reps"] != REPETITIONS_PER_RUN:
            raise ValueError(f"run {run['run_index']} has {entries['timing_reps']} repetitions")
        median_ms = ticks_to_milliseconds(entries["tick_32k_med"])
        min_ms = ticks_to_milliseconds(entries["tick_32k_min"])
        max_ms = ticks_to_milliseconds(entries["tick_32k_max"])
        run_medians_ms.append(median_ms)
        rows.append({
            "experiment_id": "E020", "variant_name": f"stories260k_forward_pass_pos31_run{run['run_index']}",
            "metric_name": "forward_pass_time_per_token", "metric_unit": "milliseconds", "value": round(median_ms, 3),
            "measurement_source": "CEmu-standin-rom", "repetitions": REPETITIONS_PER_RUN,
            "median": round(median_ms, 3), "min": round(min_ms, 3), "max": round(max_ms, 3),
            "iqr": "", "git_commit": commit, "timestamp_utc": timestamp,
        })
    grand_median_ms = statistics.median(run_medians_ms)
    spread_fraction = (max(run_medians_ms) - min(run_medians_ms)) / grand_median_ms
    rows.append({
        "experiment_id": "E020", "variant_name": "stories260k_forward_pass_pos31_all_runs",
        "metric_name": "tokens_per_second_from_median", "metric_unit": "tokens_per_second",
        "value": round(1000.0 / grand_median_ms, 4), "measurement_source": "CEmu-standin-rom",
        "repetitions": len(runs) * REPETITIONS_PER_RUN, "median": round(1000.0 / grand_median_ms, 4), "min": "",
        "max": "", "iqr": "", "git_commit": commit, "timestamp_utc": timestamp,
    })
    with RESULTS_CSV_PATH.open("w", newline="") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    FIGURE_DIRECTORY.mkdir(exist_ok=True)
    figure, axis = plt.subplots(figsize=(5, 3.2))
    axis.bar([f"run {run['run_index']}" for run in runs], run_medians_ms, color="#4a6fa5")
    axis.set_ylabel("median time per token (ms)")
    axis.set_title("E020 stories260K forward pass, CEmu-standin-rom")
    figure.tight_layout()
    figure.savefig(FIGURE_DIRECTORY / "forward_pass_median_per_run.png", dpi=150)

    SUMMARY_PATH.write_text(
        "# E020 summary [CEmu-standin-rom]\n\n"
        f"- Runs: {len(runs)}, repetitions per run: {REPETITIONS_PER_RUN} (position {31}, one forward pass per repetition).\n"
        f"- Median time per token, per run (ms): {', '.join(f'{value:.1f}' for value in run_medians_ms)}.\n"
        f"- Median over runs: {grand_median_ms:.1f} ms per token, so {1000.0 / grand_median_ms:.4f} tokens per second.\n"
        f"- Spread between run medians: {spread_fraction * 100:.3f} percent of the median.\n"
        f"- Timer resolution: 1 tick = {ticks_to_milliseconds(1):.4f} ms (32768 Hz clock).\n"
    )


if __name__ == "__main__":
    main()

"""Read the three raw CEmu runs of BENCHMEM, write results.csv, summary.md and a figure (E003, P1-T04.2).

Per-access cost = (kernel median - index-only baseline median) / element count. Baselines have different
instruction shapes from the read kernels (see conclusions.md), so only the archive-minus-RAM comparison of the
SAME kernel code (same loop, different base pointer) is treated as a clean region effect.
"""
import csv
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent
RAW_RUN_PATHS = sorted((EXPERIMENT_DIRECTORY / "raw").glob("run*.json"))
ELEMENT_COUNTS = {"8_s": 8192, "8_L": 30000, "24_s": 2730, "24_L": 10000}
REGIONS = ("ram", "vram", "arch")
MEASUREMENT_SOURCE = "CEmu-standin-rom"
REPETITIONS_PER_RUN = 31


def read_run_entries(run_path):
    with open(run_path, encoding="utf-8") as run_file:
        return json.load(run_file)["entries"]


def utc_timestamp_of_file_modification(file_path):
    return datetime.fromtimestamp(file_path.stat().st_mtime, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_commit_or_unknown():
    completed = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                               cwd=EXPERIMENT_DIRECTORY, check=False)
    return completed.stdout.strip() or "unknown"


def write_results_csv(runs, output_path):
    if not runs:
        raise ValueError("no raw runs found in raw/")
    commit = git_commit_or_unknown()
    with open(output_path, "w", newline="", encoding="utf-8") as results_file:
        writer = csv.writer(results_file)
        writer.writerow(["experiment_id", "variant_name", "metric_name", "metric_unit", "value", "measurement_source",
                         "repetitions", "median", "min", "max", "iqr", "git_commit", "timestamp_utc"])
        for variant_name in runs[0]:
            per_run_values = [run[variant_name] for run in runs]
            timestamp = utc_timestamp_of_file_modification(RAW_RUN_PATHS[0])
            median_of_runs = sorted(per_run_values)[len(per_run_values) // 2]
            writer.writerow(["E003", variant_name, "kernel_cycles_median_over_31_samples_per_kernel", "cycles",
                             median_of_runs, MEASUREMENT_SOURCE, REPETITIONS_PER_RUN, median_of_runs,
                             min(per_run_values), max(per_run_values), "", commit, timestamp])


def per_access_cycles(entries, region, width_and_pattern_and_size):
    width, pattern, size = width_and_pattern_and_size.split("_")
    count = ELEMENT_COUNTS[f"{width}_{size}"]
    kernel_key = f"{region}_{width}_{pattern}_{size}"
    baseline_key = f"base_{width}_{pattern}_{size}"
    return (entries[kernel_key] - entries[baseline_key]) / count


def write_summary_and_figure(entries):
    lines = [
        "# E003 summary ([CEmu-standin-rom], 31 samples per kernel, median of 3 runs; run-to-run spread 0 cycles)",
        "",
        "Per access in cycles = (kernel median - index-only baseline median) / element count.",
        "Columns: width_pattern_size. Read the caveats in conclusions.md before comparing across patterns.",
        "",
        "| width_pattern_size | ram | vram | archive | archive minus ram |",
        "| --- | --- | --- | --- | --- |",
    ]
    rows = []
    for width_and_pattern_and_size in ["8_seq_s", "8_seq_L", "8_str_s", "8_str_L", "24_seq_s", "24_seq_L", "24_str_s", "24_str_L"]:
        ram = per_access_cycles(entries, "ram", width_and_pattern_and_size)
        vram = per_access_cycles(entries, "vram", width_and_pattern_and_size)
        archive = per_access_cycles(entries, "arch", width_and_pattern_and_size)
        rows.append((width_and_pattern_and_size, ram, vram, archive))
        lines.append(f"| {width_and_pattern_and_size} | {ram:.2f} | {vram:.2f} | {archive:.2f} | {archive - ram:.2f} |")
    summary_path = EXPERIMENT_DIRECTORY / "summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    figure, axis = plt.subplots(figsize=(9, 4.5))
    labels = [row[0] for row in rows]
    positions = range(len(rows))
    width_bar = 0.27
    for offset, (region_name, column_index) in enumerate([("RAM", 1), ("VRAM", 2), ("archive", 3)]):
        axis.bar([p + (offset - 1) * width_bar for p in positions], [row[column_index] for row in rows],
                 width=width_bar, label=region_name)
    axis.set_xticks(list(positions))
    axis.set_xticklabels(labels, rotation=30, ha="right")
    axis.set_ylabel("cycles per access over baseline")
    axis.set_title("E003 per-access cost by region [CEmu-standin-rom]")
    axis.legend()
    figure.tight_layout()
    figure.savefig(EXPERIMENT_DIRECTORY / "figures" / "per_access_cycles_by_region.png", dpi=120)


def main():
    if not RAW_RUN_PATHS:
        raise FileNotFoundError("no raw/run*.json files; run the commands in README.md first")
    runs = [read_run_entries(path) for path in RAW_RUN_PATHS]
    write_results_csv(runs, EXPERIMENT_DIRECTORY / "results.csv")
    write_summary_and_figure(runs[0])


if __name__ == "__main__":
    main()

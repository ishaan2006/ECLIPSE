"""Read results.csv, compute per-operation cycles over the loop baseline, write summary.md and a figure."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent
ITERATIONS_PER_KERNEL = 1000
BASELINE_KERNEL = "loop1000"


def read_median_cycles_by_kernel(results_csv_path):
    with open(results_csv_path, newline="") as results_file:
        rows = list(csv.DictReader(results_file))
    medians = {row["variant_name"]: int(row["median"]) for row in rows}
    if BASELINE_KERNEL not in medians:
        raise ValueError(f"baseline kernel {BASELINE_KERNEL} missing from results.csv")
    return medians


def per_operation_cycles_over_baseline(medians):
    baseline = medians[BASELINE_KERNEL]
    return {
        kernel: (cycles - baseline) / ITERATIONS_PER_KERNEL
        for kernel, cycles in medians.items()
        if kernel != BASELINE_KERNEL
    }


def write_summary_and_figure(per_operation, output_directory):
    lines = [
        "# E002 summary ([CEmu-standin-rom], 31 repetitions, median per kernel)",
        "",
        "| operation | cycles per operation over loop baseline |",
        "| --- | --- |",
    ]
    for kernel, cycles in sorted(per_operation.items(), key=lambda item: item[1]):
        lines.append(f"| {kernel} | {cycles:.1f} |")
    (output_directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    figure_directory = output_directory / "figures"
    figure_directory.mkdir(exist_ok=True)
    names = [name for name, _ in sorted(per_operation.items(), key=lambda item: item[1])]
    values = [per_operation[name] for name in names]
    figure, axis = plt.subplots(figsize=(7, 3.5))
    axis.barh(names, values, color="#4a6fa5")
    axis.set_xlabel("cycles per operation (CEmu stand-in ROM)")
    axis.set_title("E002: per-operation cost over loop baseline")
    figure.tight_layout()
    figure.savefig(figure_directory / "per_operation_cycles.png", dpi=120)


if __name__ == "__main__":
    medians = read_median_cycles_by_kernel(EXPERIMENT_DIRECTORY / "results.csv")
    write_summary_and_figure(per_operation_cycles_over_baseline(medians), EXPERIMENT_DIRECTORY)
    print((EXPERIMENT_DIRECTORY / "summary.md").read_text())

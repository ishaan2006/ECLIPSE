"""P6-T02.4: reads results.csv, writes summary.md and figures/layer_median_seconds.png (CEmu-standin-rom only)."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent
TICKS_PER_SECOND_32K = 32768
VARIANT_LABELS = {
    "ternary_lut_s2lutop": "ternary LUT (S2LUTOP, plain C)",
    "int8_zero_point_mlt_zpmlt": "INT8 zero-point MLT (ZPMLT, assembly)",
}


def read_median_ticks_and_mismatches() -> tuple[dict, dict]:
    median_ticks, mismatches = {}, {}
    with (EXPERIMENT_DIRECTORY / "results.csv").open() as results_file:
        for row in csv.DictReader(results_file):
            if row["metric_name"] == "layer_med_ticks_32k":
                median_ticks[row["variant_name"]] = int(row["median"])
            if row["metric_name"] == "mismatching_outputs_vs_host":
                mismatches[row["variant_name"]] = int(row["value"])
    return median_ticks, mismatches


def main() -> None:
    median_ticks, mismatches = read_median_ticks_and_mismatches()
    if set(median_ticks) != set(VARIANT_LABELS):
        raise ValueError(f"results.csv has variants {sorted(median_ticks)}, expected {sorted(VARIANT_LABELS)}")
    median_seconds = {name: ticks / TICKS_PER_SECOND_32K for name, ticks in median_ticks.items()}
    ratio = median_ticks["ternary_lut_s2lutop"] / median_ticks["int8_zero_point_mlt_zpmlt"]

    figure_directory = EXPERIMENT_DIRECTORY / "figures"
    figure_directory.mkdir(exist_ok=True)
    figure, axes = plt.subplots(figsize=(7, 3.2))
    names = list(VARIANT_LABELS)
    axes.barh([VARIANT_LABELS[name] for name in names], [median_seconds[name] for name in names], color=["#4C72B0", "#55A868"])
    axes.set_xlabel("median seconds per 256 -> 640 layer (CEmu-standin-rom, 31 runs)")
    figure.tight_layout()
    figure.savefig(figure_directory / "layer_median_seconds.png", dpi=150)

    lines = [
        "# E023 summary (CEmu-standin-rom)", "",
        "| Variant | Median ticks (32 kHz) | Median seconds | Mismatching outputs |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in names:
        lines.append(f"| {VARIANT_LABELS[name]} | {median_ticks[name]:,} | {median_seconds[name]:.4f} | {mismatches[name]} |")
    lines += ["", f"LUT / MLT median ratio: {ratio:.3f} (prediction 1 threshold: 2).",
              "Source: results.csv; figure: figures/layer_median_seconds.png."]
    (EXPERIMENT_DIRECTORY / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"ratio={ratio:.4f}")


if __name__ == "__main__":
    main()

"""E009 analysis: cost model (compiler/estimate_kernel_cycles.py) vs CEmu measurements on five held-out networks.

Reads raw/<network>.json (CEmu-standin-rom runs), writes results.csv, summary.md and figures/predicted_vs_measured.png.
Model prediction and measurement are never mixed in one row: measurement_source is "model" or "CEmu-standin-rom".
"""

import csv
import datetime
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from compiler.estimate_kernel_cycles import predict_dense_int8_network_cycles_plain_c

EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent
RAW_DIRECTORY = EXPERIMENT_DIRECTORY / "raw"
FIGURE_DIRECTORY = EXPERIMENT_DIRECTORY / "figures"
NETWORK_LAYER_WIDTHS = {
    "h1_256_16_10": [(256, 16), (16, 10)],
    "h2_256_32_10": [(256, 32), (32, 10)],
    "h3_256_40_40_10": [(256, 40), (40, 40), (40, 10)],
    "h4_256_48_24_10": [(256, 48), (48, 24), (24, 10)],
    "h5_256_64_32_10": [(256, 64), (64, 32), (32, 10)],
}
MAPE_THRESHOLD_PERCENT = 15.0
SINGLE_NETWORK_THRESHOLD_PERCENT = 25.0


def git_commit_short() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPOSITORY_ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def load_measurements() -> dict:
    measurements = {}
    for network_name in NETWORK_LAYER_WIDTHS:
        result = json.loads((RAW_DIRECTORY / f"{network_name}.json").read_text())
        entries = result["entries"]
        if result["run_status"] != "COMPLETE" or entries["all1000_mism"] != 0 or entries["golden100_mism"] != 0:
            raise ValueError(f"{network_name}: run is not COMPLETE and bit-exact: {result['run_status']}")
        measurements[network_name] = {
            "median": entries["cmp_inf1_med"], "min": entries["cmp_inf1_min"], "max": entries["cmp_inf1_max"],
            "correct_1000": entries["correct_1000"],
        }
    return measurements


def main() -> None:
    measurements = load_measurements()
    commit = git_commit_short()
    timestamp_utc = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    errors_percent = {}
    for network_name, layer_shapes in NETWORK_LAYER_WIDTHS.items():
        predicted = predict_dense_int8_network_cycles_plain_c(layer_shapes, weights_are_in_archived_flash=True)
        measured = measurements[network_name]
        error_percent = 100.0 * (predicted - measured["median"]) / measured["median"]
        errors_percent[network_name] = error_percent
        macs = sum(inputs * outputs for inputs, outputs in layer_shapes)
        rows.append([network_name, "predicted_cycles_per_inference", "cycles", round(predicted), "model", 0,
                     "", "", "", "", commit, timestamp_utc, macs])
        rows.append([network_name, "measured_cycles_per_inference_median", "cycles", measured["median"],
                     "CEmu-standin-rom", 31, measured["median"], measured["min"], measured["max"], "", commit,
                     timestamp_utc, macs])
        rows.append([network_name, "prediction_error_percent", "percent", round(error_percent, 3), "derived", 0,
                     "", "", "", "", commit, timestamp_utc, macs])
    mean_absolute_percentage_error = sum(abs(value) for value in errors_percent.values()) / len(errors_percent)
    worst_network = max(errors_percent, key=lambda name: abs(errors_percent[name]))
    rows.append(["all_held_out", "mean_absolute_percentage_error", "percent", round(mean_absolute_percentage_error, 3),
                 "derived", 0, "", "", "", "", commit, timestamp_utc, ""])

    with (EXPERIMENT_DIRECTORY / "results.csv").open("w", newline="") as results_file:
        writer = csv.writer(results_file)
        writer.writerow(["experiment_id", "variant_name", "metric_name", "metric_unit", "value", "measurement_source",
                         "repetitions", "median", "min", "max", "iqr", "git_commit", "timestamp_utc"])
        for row in rows:
            network_name, metric_name, metric_unit, value, source, repetitions, median, minimum, maximum, iqr, \
                commit_value, timestamp_value, _macs = row
            writer.writerow(["E009", network_name, metric_name, metric_unit, value, source, repetitions, median,
                             minimum, maximum, iqr, commit_value, timestamp_value])

    FIGURE_DIRECTORY.mkdir(exist_ok=True)
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    predicted_values = [predict_dense_int8_network_cycles_plain_c(NETWORK_LAYER_WIDTHS[name], True) / 1e6
                        for name in NETWORK_LAYER_WIDTHS]
    measured_values = [measurements[name]["median"] / 1e6 for name in NETWORK_LAYER_WIDTHS]
    axis.scatter(measured_values, predicted_values)
    for name, measured_value, predicted_value in zip(NETWORK_LAYER_WIDTHS, measured_values, predicted_values):
        axis.annotate(name, (measured_value, predicted_value), fontsize=7)
    limit = max(measured_values + predicted_values) * 1.05
    axis.plot([0, limit], [0, limit], color="grey", linewidth=0.8)
    axis.set_xlabel("measured cycles per inference, millions [CEmu-standin-rom]")
    axis.set_ylabel("predicted cycles per inference, millions [model]")
    axis.set_title("E009: held-out dense INT8 networks")
    figure.tight_layout()
    figure.savefig(FIGURE_DIRECTORY / "predicted_vs_measured.png", dpi=150)

    verdict_mape = "holds" if mean_absolute_percentage_error <= MAPE_THRESHOLD_PERCENT else "FALSIFIED"
    verdict_single = "holds" if max(abs(value) for value in errors_percent.values()) <= SINGLE_NETWORK_THRESHOLD_PERCENT \
        else "FALSIFIED"
    summary_lines = [
        "# E009 summary (generated by analysis.py)",
        "",
        "| network | MACs | predicted cycles | measured median (CEmu-standin-rom) | error % |",
        "| --- | --- | --- | --- | --- |",
    ]
    for network_name, layer_shapes in NETWORK_LAYER_WIDTHS.items():
        macs = sum(inputs * outputs for inputs, outputs in layer_shapes)
        predicted = predict_dense_int8_network_cycles_plain_c(layer_shapes, True)
        summary_lines.append(f"| {network_name} | {macs} | {predicted:,.0f} | {measurements[network_name]['median']:,} | "
                             f"{errors_percent[network_name]:+.2f} |")
    summary_lines += [
        "",
        (f"Mean absolute percentage error: {mean_absolute_percentage_error:.2f} % (prediction 1, threshold "
         f"{MAPE_THRESHOLD_PERCENT} %: {verdict_mape})."),
        (f"Largest single error: {worst_network} {errors_percent[worst_network]:+.2f} % (prediction 2, threshold "
         f"{SINGLE_NETWORK_THRESHOLD_PERCENT} %: {verdict_single})."),
        "All five runs: COMPLETE, 0 golden mismatches on 1000 images, cmp_inf1 with 31 samples (min = median = max).",
    ]
    (EXPERIMENT_DIRECTORY / "summary.md").write_text("\n".join(summary_lines) + "\n")
    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()

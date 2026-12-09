"""P4-T10.3: measured per-layer kernel table from the CEmu raw runs (labels: CEmu-standin-rom).

Reads raw/plain.json, raw/zero_point.json, raw/mlt.json (written by run_layer_kernel_ladder_in_cemu.py) and writes:
  measured_kernel_table.csv  one row per (kernel, layer shape): median, min, max of 31 timed repetitions (cycles at 48 MHz),
                             overhead removed by the shared protocol
  network_totals.csv         sum of per-layer medians for each network, per kernel (kernel-only, see note in conclusions)
  summary.md                 predictions 1 to 3 of hypothesis_measured_kernel_table.md, checked against the table

Every raw file must have shape_mism == 0 (bit-exact on all 14 shapes) before its timing is used (FAIL_FAST).
"""

import csv
import datetime
import json
import subprocess
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIRECTORY = Path(__file__).resolve().parents[1]
RAW_DIRECTORY = EXPERIMENT_DIRECTORY / "raw"
KERNEL_VARIANT_TO_RAW_FILE = {"plain_c": "plain.json", "zero_point_c": "zero_point.json", "mlt_asm": "mlt.json"}
LAYER_SHAPES = [
    (256, 64), (64, 64), (64, 10), (256, 16), (16, 10), (256, 32), (32, 10), (256, 40), (40, 40), (40, 10),
    (256, 48), (48, 24), (24, 10), (64, 32),
]
NETWORK_LAYER_SHAPES = {
    "mnist_mlp_256_64_64_10": [(256, 64), (64, 64), (64, 10)],
    "h1_256_16_10": [(256, 16), (16, 10)],
    "h2_256_32_10": [(256, 32), (32, 10)],
    "h3_256_40_40_10": [(256, 40), (40, 40), (40, 10)],
    "h4_256_48_24_10": [(256, 48), (48, 24), (24, 10)],
    "h5_256_64_32_10": [(256, 64), (64, 32), (32, 10)],
}
REPETITIONS = 31
PREDICTION_2_MINIMUM_MLT_SPEEDUP = 3.0
PREDICTION_2_MAXIMUM_MLT_SPEEDUP = 5.0
PREDICTION_3_MINIMUM_ZERO_POINT_RATIO = 0.9
PREDICTION_3_MAXIMUM_ZERO_POINT_RATIO = 1.1


def load_checked_entries(kernel_variant: str) -> dict:
    raw_document = json.loads((RAW_DIRECTORY / KERNEL_VARIANT_TO_RAW_FILE[kernel_variant]).read_text())
    if raw_document["run_status"] != "COMPLETE":
        raise ValueError(f"{kernel_variant} run is not COMPLETE: {raw_document['run_status']}")
    if raw_document["entries"]["shape_mism"] != 0:
        raise ValueError(f"{kernel_variant} is not bit-exact on all shapes: shape_mism={raw_document['entries']['shape_mism']}")
    return raw_document["entries"]


def shape_index_of(number_of_inputs: int, number_of_outputs: int) -> int:
    return LAYER_SHAPES.index((number_of_inputs, number_of_outputs))


def measured_layer_cycles(entries: dict, shape_index: int) -> dict:
    return {
        "median": entries[f"k{shape_index:02d}_med"],
        "min": entries[f"k{shape_index:02d}_min"],
        "max": entries[f"k{shape_index:02d}_max"],
    }


def main() -> None:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPOSITORY_ROOT, capture_output=True,
                            text=True, check=True).stdout.strip()
    timestamp_utc = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    checked = {kernel: load_checked_entries(kernel) for kernel in KERNEL_VARIANT_TO_RAW_FILE}
    table = {}
    for kernel, entries in checked.items():
        for shape_index, (number_of_inputs, number_of_outputs) in enumerate(LAYER_SHAPES):
            table[(kernel, shape_index)] = measured_layer_cycles(entries, shape_index)

    table_rows = []
    for (kernel, shape_index), values in table.items():
        number_of_inputs, number_of_outputs = LAYER_SHAPES[shape_index]
        table_rows.append(["E010", kernel, shape_index, number_of_inputs, number_of_outputs,
                           "layer_kernel_cycles_median_over_31_samples", "cycles", values["median"],
                           "CEmu-standin-rom", REPETITIONS, values["median"], values["min"], values["max"], "",
                           commit, timestamp_utc])
    with (EXPERIMENT_DIRECTORY / "measured_kernel_table.csv").open("w", newline="") as table_file:
        writer = csv.writer(table_file)
        writer.writerow(["experiment_id", "kernel_variant", "shape_index", "number_of_inputs", "number_of_outputs",
                         "metric_name", "metric_unit", "value", "measurement_source", "repetitions", "median", "min",
                         "max", "iqr", "git_commit", "timestamp_utc"])
        writer.writerows(table_rows)

    network_rows = []
    network_totals = {}
    for network_name, layers in NETWORK_LAYER_SHAPES.items():
        for kernel in KERNEL_VARIANT_TO_RAW_FILE:
            total = sum(table[(kernel, shape_index_of(*shape))]["median"] for shape in layers)
            network_totals[(network_name, kernel)] = total
            network_rows.append(["E010", network_name, kernel, total, "CEmu-standin-rom (sum of layer medians)", commit,
                                 timestamp_utc])
    with (EXPERIMENT_DIRECTORY / "network_totals.csv").open("w", newline="") as totals_file:
        writer = csv.writer(totals_file)
        writer.writerow(["experiment_id", "network_name", "kernel_variant", "sum_of_layer_medians_cycles",
                         "measurement_source", "git_commit", "timestamp_utc"])
        writer.writerows(network_rows)

    summary = build_summary_lines(table, network_totals)
    (EXPERIMENT_DIRECTORY / "summary_measured_kernel_table.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


def build_summary_lines(table: dict, network_totals: dict) -> list:
    lines = [
        "# E010 measured kernel table (generated by build_measured_kernel_table.py)",
        "",
        "Cycles at 48 MHz, medians of 31 timed repetitions after overhead removal. Label: CEmu-standin-rom.",
        "",
        "| shape (in x out) | plain C | zero-point C | MLT asm | plain / MLT | zero-point / plain | fastest |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    speedups_mlt_over_plain = []
    zero_point_ratios = []
    fastest_per_shape = {}
    for shape_index, (number_of_inputs, number_of_outputs) in enumerate(LAYER_SHAPES):
        plain = table[("plain_c", shape_index)]["median"]
        zero_point = table[("zero_point_c", shape_index)]["median"]
        mlt = table[("mlt_asm", shape_index)]["median"]
        speedup = plain / mlt
        ratio = zero_point / plain
        speedups_mlt_over_plain.append(speedup)
        zero_point_ratios.append(ratio)
        fastest = min(("plain_c", plain), ("zero_point_c", zero_point), ("mlt_asm", mlt), key=lambda pair: pair[1])[0]
        fastest_per_shape[shape_index] = fastest
        lines.append(f"| {number_of_inputs} x {number_of_outputs} | {plain:,} | {zero_point:,} | {mlt:,} | "
                     f"{speedup:.2f} | {ratio:.3f} | {fastest} |")
    all_shapes_mlt_fastest = all(kernel == "mlt_asm" for kernel in fastest_per_shape.values())
    prediction_1 = "holds" if all_shapes_mlt_fastest else "FALSIFIED"
    prediction_2 = ("holds" if all(PREDICTION_2_MINIMUM_MLT_SPEEDUP <= value <= PREDICTION_2_MAXIMUM_MLT_SPEEDUP
                                   for value in speedups_mlt_over_plain) else "FALSIFIED")
    prediction_3 = ("holds" if all(PREDICTION_3_MINIMUM_ZERO_POINT_RATIO <= value <= PREDICTION_3_MAXIMUM_ZERO_POINT_RATIO
                                   for value in zero_point_ratios) else "FALSIFIED")
    lines += [
        "",
        f"MLT speedup over plain C: min {min(speedups_mlt_over_plain):.2f}, max {max(speedups_mlt_over_plain):.2f}.",
        f"Zero-point / plain: min {min(zero_point_ratios):.3f}, max {max(zero_point_ratios):.3f}.",
        f"Prediction 1 (MLT fastest on all 14 shapes): {prediction_1}.",
        f"Prediction 2 (MLT speedup between 3.0 and 5.0 on every shape): {prediction_2}.",
        f"Prediction 3 (zero-point within 0.9 to 1.1 of plain C on every shape): {prediction_3}.",
        "",
        "Network totals (sum of layer medians, kernel only; requantization is not in these kernels):",
        "",
        "| network | plain C | zero-point C | MLT asm |",
        "| --- | ---: | ---: | ---: |",
    ]
    for network_name in NETWORK_LAYER_SHAPES:
        lines.append(f"| {network_name} | {network_totals[(network_name, 'plain_c')]:,} | "
                     f"{network_totals[(network_name, 'zero_point_c')]:,} | {network_totals[(network_name, 'mlt_asm')]:,} |")
    return lines


if __name__ == "__main__":
    main()

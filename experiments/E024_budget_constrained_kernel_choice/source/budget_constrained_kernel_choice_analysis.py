"""E024 host analysis: per-matrix kernel choice (ternary LUT or INT8 zero-point) under the archive budget.

Writes results.csv rows and prints a summary. Byte counts are exact for the stated byte model in hypothesis.md.
Cycle costs are relative: a ternary LUT matrix costs its MAC count, an INT8 matrix costs its MAC count divided by
the measured ratio (E023, 256 -> 640 shape). Other shapes reuse that ratio until P4-T11.2 measures them.
"""

import csv
import sys
from pathlib import Path

import numpy as np

ARCHIVE_BUDGET_BYTES = 3 * 1024 * 1024
FIXED_NON_MATRIX_ARCHIVE_BYTES = 297_472  # embedding 262,144+4,096, norms 6,656, RoPE 16,384, tables 8,192
E023_LUT_TICKS_MEDIAN = 74_275
E023_INT8_TICKS_MEDIAN = 14_472
INT8_OVER_LUT_RATIO = E023_LUT_TICKS_MEDIAN / E023_INT8_TICKS_MEDIAN  # 5.13 for 256 -> 640 only
GROUP_SIZE_INPUTS = 128
NUMBER_OF_LAYERS = 6
GRANULE_BYTES = 16  # knapsack resolution; weights are rounded UP so the budget is never exceeded

# (name, number of input features N, number of output features M)
MATRIX_SHAPES_PER_LAYER = [
    ("wq", 256, 256),
    ("wk", 256, 64),
    ("wv", 256, 64),
    ("wo", 256, 256),
    ("w1", 256, 640),
    ("w2", 640, 256),
    ("w3", 256, 640),
]


def ternary_lut_bytes(number_of_inputs: int, number_of_outputs: int) -> int:
    if number_of_inputs % GROUP_SIZE_INPUTS:
        raise ValueError(f"input size {number_of_inputs} is not a multiple of {GROUP_SIZE_INPUTS}")
    two_bit_slot_bytes = number_of_inputs * number_of_outputs // 4
    group_scale_bytes = number_of_outputs * (number_of_inputs // GROUP_SIZE_INPUTS) * 2
    return two_bit_slot_bytes + group_scale_bytes


def int8_zero_point_bytes(number_of_inputs: int, number_of_outputs: int) -> int:
    return number_of_inputs * number_of_outputs + number_of_outputs * 2


def build_matrix_list():
    matrices = []
    for layer_index in range(NUMBER_OF_LAYERS):
        for name, n_in, m_out in MATRIX_SHAPES_PER_LAYER:
            matrices.append(
                {
                    "matrix_name": f"layer{layer_index}_{name}",
                    "number_of_inputs": n_in,
                    "number_of_outputs": m_out,
                    "macs_per_token": n_in * m_out,
                    "ternary_lut_bytes": ternary_lut_bytes(n_in, m_out),
                    "int8_zero_point_bytes": int8_zero_point_bytes(n_in, m_out),
                }
            )
    return matrices


def best_feasible_mix(matrices, budget_bytes_left_for_int8_extra):
    """Knapsack by dynamic programming. Item = matrix; choose INT8 or LUT. Maximise MACs moved to INT8.

    Returns the set of matrix indices that use INT8.
    """
    granule_count = budget_bytes_left_for_int8_extra // GRANULE_BYTES
    weights = []
    values = []
    for matrix in matrices:
        extra = matrix["int8_zero_point_bytes"] - matrix["ternary_lut_bytes"]
        weights.append(-(-extra // GRANULE_BYTES))  # ceiling
        # value = cycles saved by moving this matrix to INT8, in LUT-cycle units
        values.append(matrix["macs_per_token"] * (1.0 - 1.0 / INT8_OVER_LUT_RATIO))
    best_value = np.zeros(granule_count + 1)
    chosen = np.zeros((len(matrices), granule_count + 1), dtype=bool)
    for item_index, (weight, value) in enumerate(zip(weights, values)):
        candidate = np.full(granule_count + 1, -np.inf)
        if weight <= granule_count:
            candidate[weight:] = best_value[: granule_count + 1 - weight] + value
        take = candidate > best_value
        best_value = np.where(take, candidate, best_value)
        chosen[item_index] = take
    capacity = granule_count
    selected = []
    for item_index in range(len(matrices) - 1, -1, -1):
        if chosen[item_index, capacity]:
            selected.append(item_index)
            capacity -= weights[item_index]
    return set(selected)


def main(output_csv_path: Path) -> None:
    matrices = build_matrix_list()
    total_macs = sum(m["macs_per_token"] for m in matrices)
    lut_matrix_bytes = sum(m["ternary_lut_bytes"] for m in matrices)
    int8_matrix_bytes = sum(m["int8_zero_point_bytes"] for m in matrices)

    fixed_lut_archive_bytes = FIXED_NON_MATRIX_ARCHIVE_BYTES + lut_matrix_bytes
    all_int8_archive_bytes = FIXED_NON_MATRIX_ARCHIVE_BYTES + int8_matrix_bytes
    budget_left_for_int8_extra = ARCHIVE_BUDGET_BYTES - fixed_lut_archive_bytes

    selected_int8 = best_feasible_mix(matrices, budget_left_for_int8_extra)
    mix_archive_bytes = fixed_lut_archive_bytes + sum(
        matrices[i]["int8_zero_point_bytes"] - matrices[i]["ternary_lut_bytes"] for i in selected_int8
    )
    int8_macs = sum(matrices[i]["macs_per_token"] for i in selected_int8)
    cycles_fixed_lut = total_macs * 1.0
    cycles_mix = (total_macs - int8_macs) * 1.0 + int8_macs / INT8_OVER_LUT_RATIO

    rows = [
        ("fixed_ternary_lut_all_matrices", fixed_lut_archive_bytes, "bytes_archive", 0.0),
        ("fixed_int8_zero_point_all_matrices", all_int8_archive_bytes, "bytes_archive", 1.0),
        ("best_feasible_mix_int8_matrices", mix_archive_bytes, "bytes_archive", int8_macs / total_macs),
    ]
    standard_columns = [
        "experiment_id", "variant_name", "metric_name", "metric_unit", "value", "measurement_source",
        "repetitions", "median", "min", "max", "iqr", "git_commit", "timestamp_utc",
    ]
    with output_csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(standard_columns)
        for variant_name, value, metric_name, share in rows:
            writer.writerow(["E024", variant_name, metric_name, "bytes", value, "host-analysis", 1, "", "", "", "", "", ""])
            writer.writerow(["E024", variant_name, "int8_mac_share", "fraction", f"{share:.4f}", "host-analysis", 1, "", "", "", "", "", ""])
        writer.writerow(["E024", "mix_over_fixed_lut", "cycles_relative_estimate", "ratio",
                         f"{cycles_mix / cycles_fixed_lut:.4f}", "ESTIMATE", 1, "", "", "", "", "", ""])

    print(f"matrix MACs per token: {total_macs}")
    print(f"archive budget bytes: {ARCHIVE_BUDGET_BYTES}")
    print(f"fixed LUT archive bytes: {fixed_lut_archive_bytes}")
    print(f"fixed INT8 archive bytes: {all_int8_archive_bytes} (fits: {all_int8_archive_bytes <= ARCHIVE_BUDGET_BYTES})")
    print(f"best feasible mix archive bytes: {mix_archive_bytes}")
    print(f"INT8 matrices in mix: {len(selected_int8)} of {len(matrices)}")
    print(f"INT8 MAC share in mix: {int8_macs / total_macs:.4f}")
    print(f"cycle ratio mix / fixed LUT (ESTIMATE): {cycles_mix / cycles_fixed_lut:.4f}")
    per_type = {}
    for i in selected_int8:
        name = matrices[i]["matrix_name"].split("_", 1)[1]
        per_type[name] = per_type.get(name, 0) + 1
    print(f"INT8 choice per matrix type (count over 6 layers): {dict(sorted(per_type.items()))}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: budget_constrained_kernel_choice_analysis.py <output_csv_path>")
    main(Path(sys.argv[1]))

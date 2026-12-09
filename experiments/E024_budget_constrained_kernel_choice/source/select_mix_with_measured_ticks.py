"""P4-T11.3 (E024): budget-constrained per-matrix kernel selection with MEASURED ticks and the corrected INT8 byte model.

Replaces the v1 selection of budget_constrained_kernel_choice_analysis.py, which used the E023 ratio 5.13 for every
shape and an INT8 model of 2 bytes per row. Here:
  - ticks: CEmu-standin-rom medians of the whole-layer programs, read from experiments/E024.../results.csv
    (LUT: S2LUTOP family, INT8: I8ROWS family). Shape map: wq, wo 256x256 (A); wk, wv 256x64 (C);
    w1, w3 256x640 (the P4-T11.2.1 pair); w2 640x256 (B).
  - bytes: LUT as before; INT8 = N*M codes + 4*M (uint32 Q24 row scale) + 4*M (int32 row code sum).
  - knapsack (granule 16 bytes, weights rounded up) maximises the ticks saved under the 3 MiB archive budget.
Output: experiments/E024.../selection_with_measured_ticks.json (the selected set is used by the quality check).
Labels: the ticks are [CEmu-standin-rom]; the per-token total is a sum of isolated layer calls, ESTIMATE.

Run from the repository root:
    .venv/bin/python experiments/E024_budget_constrained_kernel_choice/source/select_mix_with_measured_ticks.py
"""

import csv
import json
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIRECTORY = REPOSITORY_ROOT / "experiments/E024_budget_constrained_kernel_choice"
RESULTS_CSV_PATH = EXPERIMENT_DIRECTORY / "results.csv"
OUTPUT_JSON_PATH = EXPERIMENT_DIRECTORY / "selection_with_measured_ticks.json"

ARCHIVE_BUDGET_BYTES = 3 * 1024 * 1024
FIXED_NON_MATRIX_ARCHIVE_BYTES = 297_472
GROUP_SIZE_INPUTS = 128
NUMBER_OF_LAYERS = 6
GRANULE_BYTES = 16
INT8_BYTES_PER_ROW = 8  # uint32 Q24 row scale + int32 row sum of codes
EXPECTED_MATRICES = 42

# matrix name -> (input features, output features, shape key used in results.csv)
MATRIX_SHAPES_PER_LAYER = {
    "wq": (256, 256, "256x256"),
    "wk": (256, 64, "256x64"),
    "wv": (256, 64, "256x64"),
    "wo": (256, 256, "256x256"),
    "w1": (256, 640, "256x640"),
    "w2": (640, 256, "640x256"),
    "w3": (256, 640, "256x640"),
}
SHAPE_TO_VARIANT_NAMES = {
    "256x256": ("ternary_lut_LUTA_256x256", "int8_row_scale_I8RA_256x256"),
    "256x64": ("ternary_lut_LUTC_256x64", "int8_row_scale_I8RC_256x64"),
    "256x640": ("ternary_lut_s2lutop_256x640", "int8_row_scale_i8rows_256x640"),
    "640x256": ("ternary_lut_LUTB_640x256", "int8_row_scale_I8RB_640x256"),
}


def read_measured_median_ticks_by_variant() -> dict:
    values = {}
    with RESULTS_CSV_PATH.open() as results_file:
        for row in csv.DictReader(results_file):
            if row["metric_name"] == "layer_med_ticks_32k":
                values[row["variant_name"]] = int(row["value"])
    return values


def ticks_for_shape(shape_key: str, measured: dict) -> tuple[int, int]:
    lut_variant, int8_variant = SHAPE_TO_VARIANT_NAMES[shape_key]
    if lut_variant not in measured or int8_variant not in measured:
        raise KeyError(f"missing measured medians for shape {shape_key}")
    return measured[lut_variant], measured[int8_variant]


def ternary_lut_bytes(number_of_inputs: int, number_of_outputs: int) -> int:
    return number_of_inputs * number_of_outputs // 4 + number_of_outputs * (number_of_inputs // GROUP_SIZE_INPUTS) * 2


def int8_row_scale_bytes(number_of_inputs: int, number_of_outputs: int) -> int:
    return number_of_inputs * number_of_outputs + INT8_BYTES_PER_ROW * number_of_outputs


def build_matrices(measured: dict) -> list[dict]:
    matrices = []
    for layer_index in range(NUMBER_OF_LAYERS):
        for name, (n_in, m_out, shape_key) in MATRIX_SHAPES_PER_LAYER.items():
            lut_ticks, int8_ticks = ticks_for_shape(shape_key, measured)
            matrices.append({
                "matrix_name": f"layer{layer_index}_{name}", "number_of_inputs": n_in, "number_of_outputs": m_out,
                "macs_per_token": n_in * m_out, "shape_key": shape_key,
                "ternary_lut_bytes": ternary_lut_bytes(n_in, m_out),
                "int8_row_scale_bytes": int8_row_scale_bytes(n_in, m_out),
                "ternary_lut_ticks": lut_ticks, "int8_ticks": int8_ticks,
            })
    if len(matrices) != EXPECTED_MATRICES:
        raise ValueError(f"expected {EXPECTED_MATRICES} matrices, built {len(matrices)}")
    return matrices


def best_feasible_mix_by_ticks_saved(matrices: list[dict], budget_bytes_for_int8_extra: int) -> set[int]:
    granule_count = budget_bytes_for_int8_extra // GRANULE_BYTES
    weights = []
    values = []
    for matrix in matrices:
        extra_bytes = matrix["int8_row_scale_bytes"] - matrix["ternary_lut_bytes"]
        weights.append(-(-extra_bytes // GRANULE_BYTES))
        values.append(float(matrix["ternary_lut_ticks"] - matrix["int8_ticks"]))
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


def main() -> None:
    measured = read_measured_median_ticks_by_variant()
    matrices = build_matrices(measured)
    lut_matrix_bytes = sum(m["ternary_lut_bytes"] for m in matrices)
    int8_matrix_bytes = sum(m["int8_row_scale_bytes"] for m in matrices)
    fixed_lut_archive_bytes = FIXED_NON_MATRIX_ARCHIVE_BYTES + lut_matrix_bytes
    fixed_int8_archive_bytes = FIXED_NON_MATRIX_ARCHIVE_BYTES + int8_matrix_bytes
    budget_for_int8_extra = ARCHIVE_BUDGET_BYTES - fixed_lut_archive_bytes

    selected = best_feasible_mix_by_ticks_saved(matrices, budget_for_int8_extra)
    mix_archive_bytes = fixed_lut_archive_bytes + sum(
        matrices[i]["int8_row_scale_bytes"] - matrices[i]["ternary_lut_bytes"] for i in selected)
    if mix_archive_bytes > ARCHIVE_BUDGET_BYTES:
        raise ValueError(f"mix archive {mix_archive_bytes} exceeds the budget")

    total_macs = sum(m["macs_per_token"] for m in matrices)
    int8_macs = sum(matrices[i]["macs_per_token"] for i in selected)
    lut_ticks_per_token = sum(m["ternary_lut_ticks"] for m in matrices)
    mix_ticks_per_token = sum(matrices[i]["int8_ticks"] if i in selected else matrices[i]["ternary_lut_ticks"]
                              for i in range(len(matrices)))
    selected_names = sorted(matrices[i]["matrix_name"] for i in selected)
    result = {
        "experiment": "E024", "task": "P4-T11.3", "labels": {"ticks": "CEmu-standin-rom", "per_token_total": "ESTIMATE"},
        "archive_budget_bytes": ARCHIVE_BUDGET_BYTES,
        "fixed_ternary_lut_archive_bytes": fixed_lut_archive_bytes,
        "fixed_int8_row_scale_archive_bytes": fixed_int8_archive_bytes,
        "fixed_int8_fits_budget": fixed_int8_archive_bytes <= ARCHIVE_BUDGET_BYTES,
        "mix_archive_bytes": mix_archive_bytes,
        "int8_matrix_count_in_mix": len(selected),
        "int8_mac_share_in_mix": round(int8_macs / total_macs, 4),
        "lut_ticks_per_token_sum_of_layer_calls": lut_ticks_per_token,
        "mix_ticks_per_token_sum_of_layer_calls": mix_ticks_per_token,
        "mix_over_fixed_lut_ticks_ratio": round(mix_ticks_per_token / lut_ticks_per_token, 4),
        "int8_matrices_in_mix": selected_names,
    }
    OUTPUT_JSON_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "int8_matrices_in_mix"}, indent=2))
    print("int8 matrices in mix:", len(selected_names))
    print(OUTPUT_JSON_PATH)


if __name__ == "__main__":
    main()

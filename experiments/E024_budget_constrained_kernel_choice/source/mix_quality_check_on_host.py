"""P4-T11.3: validation quality of the E024 mix when its INT8 matrices use ONE scale per output row (host only).

The E024 INT8 kernel stores one int8 weight row and one scale per output row. The Stage 2 student stores ternary codes
with one Q8.8 scale per group of 128 inputs. So an INT8 matrix in the mix must be requantized: its dequantized weights
(codes times group scales, the same float model E016 evaluates) are rounded to int8 with one scale per row.

This script measures the validation loss of three models, all evaluated with the teacher's fixed validation windows:
  baseline     the E016 student (all matrices ternary g128, float group scales)
  mix          the E024 best feasible mix: 28 of 42 matrices requantized to int8 per row, 14 kept ternary
  fixed_int8   all 42 matrices requantized to int8 per row (the all-INT8 format, for context)

Output: experiments/E024_budget_constrained_kernel_choice/quality_check_on_host.json
Labels: host-CPU or host-MPS (the device is printed in the output). Run from the repository root:
    .venv/bin/python experiments/E024_budget_constrained_kernel_choice/source/mix_quality_check_on_host.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from train_stage2_teacher import VALID_TOKENS_PATH, evaluate_validation_loss

from compiler.export_ternary_student_into_eclipse_ir import (
    _state_dict_key_for_layer_name,
    build_eval_model,
    float_scale_ternary_weights_by_state_key,
    float_weights_for_student,
    load_student_checkpoint,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT_PATH = REPOSITORY_ROOT / "build/E016/none/student.pt"
OUTPUT_PATH = REPOSITORY_ROOT / "experiments/E024_budget_constrained_kernel_choice/quality_check_on_host_measured_selection.json"
SELECTION_PATH = REPOSITORY_ROOT / "experiments/E024_budget_constrained_kernel_choice/selection_with_measured_ticks.json"
# Optional arguments (P4-T11.5.2): selection JSON and output JSON. Defaults are the E024 P4-T11.3 selection.
if len(sys.argv) == 3:
    SELECTION_PATH = Path(sys.argv[1]).resolve()
    OUTPUT_PATH = Path(sys.argv[2]).resolve()
INT8_MAXIMUM_CODE = 127
VALIDATION_DEVICE = "cpu"  # same device for all three models so that the comparison is fair


def load_int8_matrix_names_of_measured_selection() -> set[str]:
    """Names in the layerL_name form written by select_mix_with_measured_ticks.py (P4-T11.3)."""
    selection = json.loads(SELECTION_PATH.read_text())
    list_key = "int8_matrices_in_mix" if "int8_matrices_in_mix" in selection else "int8_matrices"
    names = {name.replace("_", ".", 1) for name in selection[list_key]}
    if not names:
        raise ValueError("selection has no INT8 matrices")
    return names


def requantize_matrix_to_int8_with_one_scale_per_row(dequantized_weights: np.ndarray) -> np.ndarray:
    """Round each row to int8 with its own symmetric scale, then return the dequantized float matrix."""
    row_maximum_absolute = np.max(np.abs(dequantized_weights), axis=1, keepdims=True)
    if np.any(row_maximum_absolute == 0):
        raise ValueError("a weight row is all zeros; its int8 scale would be undefined")
    row_scale = row_maximum_absolute / INT8_MAXIMUM_CODE
    int8_codes = np.clip(np.rint(dequantized_weights / row_scale), -INT8_MAXIMUM_CODE, INT8_MAXIMUM_CODE)
    return int8_codes * row_scale


def main() -> None:
    checkpoint = load_student_checkpoint(CHECKPOINT_PATH)
    number_of_layers = checkpoint["model_arguments"]["n_layers"]
    named_float_weights = float_weights_for_student(checkpoint)
    baseline_weights_by_key = float_scale_ternary_weights_by_state_key(named_float_weights, number_of_layers)

    int8_names = load_int8_matrix_names_of_measured_selection()

    mix_weights_by_key = dict(baseline_weights_by_key)
    fixed_int8_weights_by_key = dict(baseline_weights_by_key)
    replaced_in_mix = 0
    for layer_name, _ in float_weights_for_student(checkpoint):
        key = _state_dict_key_for_layer_name(layer_name, number_of_layers)
        int8_weights = requantize_matrix_to_int8_with_one_scale_per_row(baseline_weights_by_key[key])
        fixed_int8_weights_by_key[key] = int8_weights
        if layer_name in int8_names:
            mix_weights_by_key[key] = int8_weights
            replaced_in_mix += 1
    if replaced_in_mix != len(int8_names):
        raise ValueError(f"replaced {replaced_in_mix} matrices in the mix, expected {len(int8_names)}")

    relative_errors = [
        float(np.max(np.abs(fixed_int8_weights_by_key[key] - baseline_weights_by_key[key]))
              / np.max(np.abs(baseline_weights_by_key[key])))
        for key in baseline_weights_by_key
    ]
    requantization_error_maximum_over_row_maximum = {"max_over_matrices": max(relative_errors),
                                                     "mean_over_matrices": float(np.mean(relative_errors))}
    print("requantization error (max abs error / max abs weight per matrix):", requantization_error_maximum_over_row_maximum)

    results = {}
    for variant_name, weights_by_key in [("baseline_ternary_g128", baseline_weights_by_key),
                                         ("mix_int8_per_row_selected_set", mix_weights_by_key),
                                         ("fixed_int8_per_row_all_42", fixed_int8_weights_by_key)]:
        torch.manual_seed(0)
        model = build_eval_model(checkpoint, weights_by_key).to(VALIDATION_DEVICE)
        validation_loss = evaluate_validation_loss(model, _load_valid_tokens(), VALIDATION_DEVICE, 32)
        results[variant_name] = validation_loss
        print(f"{variant_name}: validation loss {validation_loss:.6f} nats [host-CPU]")

    output = {
        "experiment": "E024",
        "task": "P4-T11.3",
        "label": "host-CPU",
        "checkpoint": "build/E016/none/student.pt",
        "int8_matrix_names_in_mix": sorted(int8_names),
        "validation_loss_nats": results,
        "requantization_error_relative_to_matrix_maximum": requantization_error_maximum_over_row_maximum,
    }
    OUTPUT_PATH.write_text(json.dumps(output, indent=2) + "\n")
    print(OUTPUT_PATH)


def _load_valid_tokens() -> np.ndarray:
    return np.memmap(VALID_TOKENS_PATH, dtype="<u2", mode="r")


if __name__ == "__main__":
    main()

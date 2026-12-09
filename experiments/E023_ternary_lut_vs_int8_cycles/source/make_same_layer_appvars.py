"""P6-T02.1: one 256x640 ternary layer prepared for both kernels (host only).

Both kernels compute the same integer dot products on the same ternary codes:
  - INT8 zero-point kernel (MLT assembly, E006 rung 3): weights stored as code + 128 (uint8),
    activations as uint8. Its output is sum(code * activation_uint8) after removing the zero point.
  - Ternary LUT kernel (subset-sum tables, P5-T01.3): codes in 2-bit slots, activations int8.
Activations are shifted by +128 so that both kernels see the same unsigned input:
  activation_uint8 = activation_int8 + 128.

Inputs: build/P5-T01.3.2 (LTOPIN, LTOPW, LTOPS: the golden S2LUTOP layer, layer0.w1).
Outputs (build/P6-T02.1/):
  ZPX.8xv    activations uint8, 256 bytes
  ZPW00..03  zero-point weights uint8, 160 rows each (40,960 bytes per AppVar)
  ZPGO.8xv   expected INT8 accumulators, 640 little-endian int32 values
  manifest.json
The host check: the LUT subset-sum reference, run on the same uint8 activations, must equal ZPGO.
"""

import json
from pathlib import Path

import numpy as np

from reference.fnv1a_32 import fnv1a_32
from reference.stage2_ternary_llama_reference import quantize_input_vector_to_int8_q16
from reference.ternary_lut_subset_sum_reference import (
    encode_ternary_codes_as_plus_and_minus_masks,
    run_ternary_dense_layer_with_subset_sum_lookup_tables,
)
from reference.ternary_packing import unpack_two_bit_slots_into_ternary_codes
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
LUT_GOLDEN_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.3.2"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/P6-T02.1"
OUTPUT_FEATURES, INPUT_FEATURES = 640, 256
ROWS_PER_WEIGHT_APPVAR = 160
ZERO_POINT = 128
GROUP_SIZE_INPUTS = 4


def read_lut_golden_payload(appvar_name: str) -> bytes:
    return (LUT_GOLDEN_DIRECTORY / f"{appvar_name}.bin").read_bytes()


def main() -> None:
    packed_bytes = np.frombuffer(read_lut_golden_payload("LTOPW"), dtype=np.uint8)
    codes = unpack_two_bit_slots_into_ternary_codes(packed_bytes, OUTPUT_FEATURES * INPUT_FEATURES)
    codes_out_by_in = codes.reshape(OUTPUT_FEATURES, INPUT_FEATURES).astype(np.int64)

    input_q16 = np.frombuffer(read_lut_golden_payload("LTOPIN"), dtype="<i4").astype(np.int64)
    activation_int8, activation_scale_q16 = quantize_input_vector_to_int8_q16(input_q16)
    activation_uint8 = (activation_int8.astype(np.int64) + ZERO_POINT).astype(np.uint8)

    expected_accumulators = (codes_out_by_in @ activation_uint8.astype(np.int64)).astype("<i4")
    # The zero-point kernel subtracts 128 * sum(activation_uint8) from sum((code + 128) * activation).
    # This equals sum(code * activation_uint8), which is what the check below uses.
    zero_point_weights_uint8 = (codes_out_by_in + ZERO_POINT).astype(np.uint8)

    lut_reference_accumulators = run_ternary_dense_layer_with_subset_sum_lookup_tables(
        activation_uint8,
        *encode_ternary_codes_as_plus_and_minus_masks(codes_out_by_in, GROUP_SIZE_INPUTS),
        GROUP_SIZE_INPUTS,
    )
    if not np.array_equal(lut_reference_accumulators.astype(np.int64), expected_accumulators.astype(np.int64)):
        raise ValueError("LUT subset-sum reference disagrees with the INT8 accumulators on the same activations")

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    convert_raw_bytes_to_archived_appvar(activation_uint8.tobytes(), "ZPX", OUTPUT_DIRECTORY)
    weight_appvar_names = []
    for appvar_index in range(OUTPUT_FEATURES // ROWS_PER_WEIGHT_APPVAR):
        first_row = appvar_index * ROWS_PER_WEIGHT_APPVAR
        appvar_name = f"ZPW{appvar_index:02d}"
        block = zero_point_weights_uint8[first_row:first_row + ROWS_PER_WEIGHT_APPVAR].tobytes()
        convert_raw_bytes_to_archived_appvar(block, appvar_name, OUTPUT_DIRECTORY)
        weight_appvar_names.append(appvar_name)
    convert_raw_bytes_to_archived_appvar(expected_accumulators.tobytes(), "ZPGO", OUTPUT_DIRECTORY)

    manifest = {
        "experiment": "E023",
        "layer": "layer0.w1 (same codes as S2LUTOP)",
        "input_features": INPUT_FEATURES,
        "output_features": OUTPUT_FEATURES,
        "activation_scale_q16": int(activation_scale_q16),
        "zero_point": ZERO_POINT,
        "weight_appvars": weight_appvar_names,
        "expected_accumulators_fnv1a32": fnv1a_32(expected_accumulators.tobytes()),
        "weight_bytes_total": int(zero_point_weights_uint8.size),
    }
    (OUTPUT_DIRECTORY / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

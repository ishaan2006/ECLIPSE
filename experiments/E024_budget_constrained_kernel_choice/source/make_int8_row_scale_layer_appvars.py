"""P4-T11.2.1: AppVars and host golden for the INT8 row-scale layer (program I8ROWS), 256 -> 640 (host only).

Same layer as S2LUTOP (build/P5-T01.3.2: LTOPIN, LTOPW, LTOPS). The ternary codes and their Q8.8 group scales are
dequantized, then requantized to int8 with ONE scale per output row (the E024 INT8 format, see
mix_quality_check_on_host.py). Scales are stored as uint32 Q24 because a Q8.8 row scale is about 3e-4 here and would
round to zero.

Golden: int64 arithmetic, the same rules the calculator uses:
  activation codes = quantize_input_vector_to_int8_q16(LTOPIN) (same rule as S2LUTOP)
  accumulator[row] = sum(int8_code * activation_code)            (exact, |value| < 2^23)
  output_q16[row]  = (accumulator * row_scale_q24 * activation_scale_q16 + 2^23) >> 24

AppVars written to build/P4-T11.2.1/int8_row_scale/ (names within 8 characters):
  LTOPIN          Q16 input (copy of build/P5-T01.3.2/LTOPIN, same bytes)
  I8RW00..03      weights as code + 128 (uint8), 160 rows each
  I8RSUM          sum of int8 codes per row (int32 LE)
  I8RS            row scale, uint32 LE, Q24
  I8RGO           expected output, 640 int32 LE
manifest.json records the accumulator bound, the scale range and the distance from the LUT golden (LTOPGO).

Run from the repository root:
    .venv/bin/python experiments/E024_budget_constrained_kernel_choice/source/make_int8_row_scale_layer_appvars.py
"""

import json
from pathlib import Path

import numpy as np

from reference.fnv1a_32 import fnv1a_32
from reference.stage2_ternary_llama_reference import quantize_input_vector_to_int8_q16
from reference.ternary_packing import unpack_two_bit_slots_into_ternary_codes
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
LUT_GOLDEN_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.3.2"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/P4-T11.2.1/int8_row_scale"
OUTPUT_FEATURES, INPUT_FEATURES = 640, 256
SCALE_BLOCK_INPUTS = 128
ROWS_PER_WEIGHT_APPVAR = 160
ZERO_POINT = 128
INT8_CODE_MAXIMUM = 127
ROW_SCALE_FRACTION_BITS = 24
ACCUMULATOR_LIMIT = 2**23
OUTPUT_INT32_LIMIT = 2**31


def read_lut_golden_payload(appvar_name: str) -> bytes:
    return (LUT_GOLDEN_DIRECTORY / f"{appvar_name}.bin").read_bytes()


def dequantize_ternary_weights_with_group_scales(packed_bytes: bytes, scales_q88: np.ndarray) -> np.ndarray:
    codes = unpack_two_bit_slots_into_ternary_codes(np.frombuffer(packed_bytes, dtype=np.uint8),
                                                    OUTPUT_FEATURES * INPUT_FEATURES)
    codes = codes.reshape(OUTPUT_FEATURES, INPUT_FEATURES).astype(np.float64)
    group_scales = scales_q88.reshape(OUTPUT_FEATURES, INPUT_FEATURES // SCALE_BLOCK_INPUTS) / 256.0
    return codes * np.repeat(group_scales, SCALE_BLOCK_INPUTS, axis=1)


def requantize_rows_to_int8_with_q24_scales(dequantized: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    row_maximum_absolute = np.max(np.abs(dequantized), axis=1)
    row_scale_q24 = np.maximum(1, np.rint(row_maximum_absolute / INT8_CODE_MAXIMUM * 2**ROW_SCALE_FRACTION_BITS))
    row_scale_q24 = row_scale_q24.astype(np.int64)
    codes = np.rint(dequantized * 2**ROW_SCALE_FRACTION_BITS / row_scale_q24[:, None])
    codes = np.clip(codes, -INT8_CODE_MAXIMUM, INT8_CODE_MAXIMUM).astype(np.int64)
    return codes, row_scale_q24


def main() -> None:
    packed_ternary_weights = read_lut_golden_payload("LTOPW")
    scales_q88 = np.frombuffer(read_lut_golden_payload("LTOPS"), dtype="<u2").astype(np.float64)
    input_bytes = read_lut_golden_payload("LTOPIN")
    input_q16 = np.frombuffer(input_bytes, dtype="<i4").astype(np.int64)
    lut_golden_output_q16 = np.frombuffer(read_lut_golden_payload("LTOPGO"), dtype="<i4").astype(np.int64)

    dequantized = dequantize_ternary_weights_with_group_scales(packed_ternary_weights, scales_q88)
    codes, row_scale_q24 = requantize_rows_to_int8_with_q24_scales(dequantized)
    activation_int8, activation_scale_q16 = quantize_input_vector_to_int8_q16(input_q16)

    accumulators = codes @ activation_int8.astype(np.int64)
    if np.any(np.abs(accumulators) >= ACCUMULATOR_LIMIT):
        raise OverflowError("accumulator exceeds the signed 24-bit bound the calculator relies on")
    scaled = accumulators * row_scale_q24 * int(activation_scale_q16)
    rounding_offset = 1 << (ROW_SCALE_FRACTION_BITS - 1)
    output_q16 = (scaled + rounding_offset) >> ROW_SCALE_FRACTION_BITS
    if np.any(np.abs(output_q16) >= OUTPUT_INT32_LIMIT):
        raise OverflowError("output exceeds int32")

    maximum_output_difference_from_lut = int(np.max(np.abs(output_q16 - lut_golden_output_q16)))
    maximum_lut_output = int(np.max(np.abs(lut_golden_output_q16)))
    relative_difference_from_lut = maximum_output_difference_from_lut / maximum_lut_output
    if relative_difference_from_lut > 0.02:
        raise ValueError(f"INT8 output differs from the LUT golden by {relative_difference_from_lut:.4f} of the maximum")

    zero_point_codes_uint8 = (codes + ZERO_POINT).astype(np.uint8)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    convert_raw_bytes_to_archived_appvar(input_bytes, "LTOPIN", OUTPUT_DIRECTORY)
    weight_appvar_names = []
    for appvar_index in range(OUTPUT_FEATURES // ROWS_PER_WEIGHT_APPVAR):
        first_row = appvar_index * ROWS_PER_WEIGHT_APPVAR
        appvar_name = f"I8RW{appvar_index:02d}"
        block = zero_point_codes_uint8[first_row:first_row + ROWS_PER_WEIGHT_APPVAR].tobytes()
        convert_raw_bytes_to_archived_appvar(block, appvar_name, OUTPUT_DIRECTORY)
        weight_appvar_names.append(appvar_name)
    convert_raw_bytes_to_archived_appvar(codes.sum(axis=1).astype("<i4").tobytes(), "I8RSUM", OUTPUT_DIRECTORY)
    convert_raw_bytes_to_archived_appvar(row_scale_q24.astype("<u4").tobytes(), "I8RS", OUTPUT_DIRECTORY)
    convert_raw_bytes_to_archived_appvar(output_q16.astype("<i4").tobytes(), "I8RGO", OUTPUT_DIRECTORY)

    manifest = {
        "experiment": "E024",
        "task": "P4-T11.2.1",
        "layer": "layer0.w1 (same codes as S2LUTOP, requantized to int8 per row)",
        "input_features": INPUT_FEATURES,
        "output_features": OUTPUT_FEATURES,
        "activation_scale_q16": int(activation_scale_q16),
        "row_scale_fraction_bits": ROW_SCALE_FRACTION_BITS,
        "row_scale_q24_minimum": int(row_scale_q24.min()),
        "row_scale_q24_maximum": int(row_scale_q24.max()),
        "maximum_accumulator_absolute": int(np.max(np.abs(accumulators))),
        "maximum_output_difference_from_lut_golden_q16": maximum_output_difference_from_lut,
        "relative_difference_from_lut_golden": relative_difference_from_lut,
        "weight_appvars": weight_appvar_names,
        "expected_output_fnv1a32": fnv1a_32(output_q16.astype("<i4").tobytes()),
    }
    (OUTPUT_DIRECTORY / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

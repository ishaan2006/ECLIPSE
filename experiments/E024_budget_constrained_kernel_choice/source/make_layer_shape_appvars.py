"""P4-T11.2.2: AppVars and host goldens for the LUT layer (S2LUTOP family) and the INT8 row-scale layer (I8ROWS family)
at the three other Stage 2 shapes (host only). Shapes are named by letter, as in the program names:
  A  256 -> 256   programs LUTA, I8RA
  B  640 -> 256   programs LUTB, I8RB
  C  256 -> 64    programs LUTC, I8RC
Data are seeded random (rng seed 2026): ternary codes uniform over {-1, 0, +1}, Q8.8 group scales uniform over 4..12
(the range of the real layer, build/P5-T01.3.2/LTOPS), Q16 inputs normal with standard deviation 2^15. Timing depends on
the shape, not on the values (no value-dependent branch in the timed loops), so random data measure the same work.

The LUT golden uses the S2LUTOP rule: block sums of codes times int8 activation codes, times the Q8.8 group scale, summed
over blocks in 64 bits, then (acc * activation_scale_q16 + 128) >> 8. The INT8 golden is the one of
make_int8_row_scale_layer_appvars.py (one Q24 scale per row). Both rules are checked here against the real 256 -> 640
layer (build/P5-T01.3.2 LTOPGO): the formulas must reproduce it exactly, otherwise this script raises.

Output: build/P4-T11.2.2/<letter>/ with LTOPIN, LTOPW, LTOPS, LTOPGO, I8RW00.., I8RSUM, I8RS, I8RGO, manifest.json.
Run from the repository root:
    PYTHONPATH=$PWD .venv/bin/python experiments/E024_budget_constrained_kernel_choice/source/make_layer_shape_appvars.py
"""

import importlib.util
import json
from pathlib import Path

import numpy as np

from reference.fnv1a_32 import fnv1a_32
from reference.stage2_ternary_llama_reference import quantize_input_vector_to_int8_q16
from reference.ternary_packing import pack_ternary_codes_into_two_bit_slots, unpack_two_bit_slots_into_ternary_codes
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
GENERATOR_PATH = REPOSITORY_ROOT / "experiments/E024_budget_constrained_kernel_choice/source/make_int8_row_scale_layer_appvars.py"
REAL_LAYER_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.3.2"
OUTPUT_ROOT = REPOSITORY_ROOT / "build/P4-T11.2.2"
SHAPES = {
    "A": {"input_features": 256, "output_features": 256, "rows_per_weight_appvar": 64},
    "B": {"input_features": 640, "output_features": 256, "rows_per_weight_appvar": 64},
    "C": {"input_features": 256, "output_features": 64, "rows_per_weight_appvar": 64},
}
SCALE_BLOCK_INPUTS = 128
RANDOM_SEED = 2026
ZERO_POINT = 128
LUT_OUTPUT_LIMIT = 2**31


def load_int8_generator_module():
    specification = importlib.util.spec_from_file_location("e024_int8_row_scale_generator", GENERATOR_PATH)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def lut_golden_output_q16(input_q16, codes, scales_q88):
    activation_int8, activation_scale_q16 = quantize_input_vector_to_int8_q16(input_q16)
    products = codes.astype(np.int64) * activation_int8.astype(np.int64)
    block_sums = products.reshape(codes.shape[0], -1, SCALE_BLOCK_INPUTS).sum(axis=2)
    accumulator = (block_sums * scales_q88.astype(np.int64)).sum(axis=1)
    output_values = (accumulator * int(activation_scale_q16) + 128) >> 8
    if np.any(np.abs(output_values) >= LUT_OUTPUT_LIMIT):
        raise OverflowError("LUT output exceeds int32")
    return output_values, activation_int8, int(activation_scale_q16)


def check_formulas_reproduce_the_real_layer(generator):
    packed = (REAL_LAYER_DIRECTORY / "LTOPW.bin").read_bytes()
    codes = unpack_two_bit_slots_into_ternary_codes(np.frombuffer(packed, dtype=np.uint8), 640 * 256).reshape(640, 256)
    scales = np.frombuffer((REAL_LAYER_DIRECTORY / "LTOPS.bin").read_bytes(), dtype="<u2").reshape(640, 2)
    input_q16 = np.frombuffer((REAL_LAYER_DIRECTORY / "LTOPIN.bin").read_bytes(), dtype="<i4").astype(np.int64)
    golden = np.frombuffer((REAL_LAYER_DIRECTORY / "LTOPGO.bin").read_bytes(), dtype="<i4").astype(np.int64)
    lut_output, _, _ = lut_golden_output_q16(input_q16, codes, scales)
    if not np.array_equal(lut_output, golden):
        raise ValueError("LUT golden formula does not reproduce S2LUTOP's expected output on the real layer")


def build_shape(letter, shape, generator, rng):
    input_features, output_features = shape["input_features"], shape["output_features"]
    codes = rng.integers(-1, 2, size=(output_features, input_features), endpoint=False)
    codes = codes.astype(np.int64)
    scales_q88 = rng.integers(4, 13, size=(output_features, input_features // SCALE_BLOCK_INPUTS)).astype(np.int64)
    input_q16 = np.rint(rng.normal(0.0, 2**15, size=input_features)).astype(np.int64)

    lut_output, _, _ = lut_golden_output_q16(input_q16, codes, scales_q88)
    directory = OUTPUT_ROOT / letter
    directory.mkdir(parents=True, exist_ok=True)
    convert_raw_bytes_to_archived_appvar(input_q16.astype("<i4").tobytes(), "LTOPIN", directory)
    convert_raw_bytes_to_archived_appvar(pack_ternary_codes_into_two_bit_slots(codes.reshape(-1)).tobytes(), "LTOPW", directory)
    convert_raw_bytes_to_archived_appvar(scales_q88.astype("<u2").tobytes(), "LTOPS", directory)
    convert_raw_bytes_to_archived_appvar(lut_output.astype("<i4").tobytes(), "LTOPGO", directory)

    dequantized = codes.astype(np.float64) * np.repeat(scales_q88 / 256.0, SCALE_BLOCK_INPUTS, axis=1)
    int8_codes, row_scale_q24 = generator.requantize_rows_to_int8_with_q24_scales(dequantized)
    activation_int8, activation_scale_q16 = quantize_input_vector_to_int8_q16(input_q16)
    accumulators = int8_codes @ activation_int8.astype(np.int64)
    if np.any(np.abs(accumulators) >= generator.ACCUMULATOR_LIMIT):
        raise OverflowError(f"shape {letter}: accumulator exceeds 24 bits")
    scaled = accumulators * row_scale_q24 * int(activation_scale_q16)
    int8_output = (scaled + (1 << (generator.ROW_SCALE_FRACTION_BITS - 1))) >> generator.ROW_SCALE_FRACTION_BITS
    if np.any(np.abs(int8_output) >= generator.OUTPUT_INT32_LIMIT):
        raise OverflowError(f"shape {letter}: INT8 output exceeds int32")

    rows_per_appvar = shape["rows_per_weight_appvar"]
    weight_appvar_names = []
    zero_point_codes = (int8_codes + ZERO_POINT).astype(np.uint8)
    for appvar_index in range(output_features // rows_per_appvar):
        appvar_name = f"I8RW{appvar_index:02d}"
        block = zero_point_codes[appvar_index * rows_per_appvar:(appvar_index + 1) * rows_per_appvar]
        convert_raw_bytes_to_archived_appvar(block.tobytes(), appvar_name, directory)
        weight_appvar_names.append(appvar_name)
    convert_raw_bytes_to_archived_appvar(int8_codes.sum(axis=1).astype("<i4").tobytes(), "I8RSUM", directory)
    convert_raw_bytes_to_archived_appvar(row_scale_q24.astype("<u4").tobytes(), "I8RS", directory)
    convert_raw_bytes_to_archived_appvar(int8_output.astype("<i4").tobytes(), "I8RGO", directory)

    manifest = {
        "experiment": "E024", "task": "P4-T11.2.2", "shape": letter,
        "input_features": input_features, "output_features": output_features,
        "random_seed": RANDOM_SEED, "activation_scale_q16": int(activation_scale_q16),
        "lut_expected_output_fnv1a32": fnv1a_32(lut_output.astype("<i4").tobytes()),
        "int8_expected_output_fnv1a32": fnv1a_32(int8_output.astype("<i4").tobytes()),
        "int8_relative_difference_from_lut_golden":
            float(np.max(np.abs(int8_output - lut_output)) / np.max(np.abs(lut_output))),
        "weight_appvars": weight_appvar_names,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    generator = load_int8_generator_module()
    check_formulas_reproduce_the_real_layer(generator)
    rng = np.random.default_rng(RANDOM_SEED)
    for letter, shape in SHAPES.items():
        manifest = build_shape(letter, shape, generator, rng)
        print(json.dumps(manifest))
        if manifest["int8_relative_difference_from_lut_golden"] > 0.02:
            raise ValueError(f"shape {letter}: INT8 output too far from the LUT golden")


if __name__ == "__main__":
    main()

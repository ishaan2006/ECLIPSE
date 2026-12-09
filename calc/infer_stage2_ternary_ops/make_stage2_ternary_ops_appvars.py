"""P5-T01.3.2: archived AppVars for program S2LUTOP (ternary LUT dense layer layer0.w1). Host only.

Inputs: golden/stage2_ops (written by compiler/write_stage2_op_vectors.py from the Stage 2 IR).
Outputs:
  build/P5-T01.3.2/          golden set: LTOPIN, LTOPW, LTOPS, LTOPGO (archived AppVars, convbin) and manifest.json
  build/P5-T01.3.2/negative/ negative control: the same set with ONE ternary code flipped in LTOPW.
The negative control is checked on the host: the flip must change the reference output, otherwise the control is void.
"""

import json
from pathlib import Path

import numpy as np

from reference.fnv1a_32 import fnv1a_32
from reference.stage2_ternary_llama_reference import (
    make_ternary_linear_layer,
    quantize_input_vector_to_int8_q16,
    run_ternary_linear_with_group_scales_q16,
)
from reference.ternary_packing import unpack_two_bit_slots_into_ternary_codes
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
OP_VECTOR_DIRECTORY = REPOSITORY_ROOT / "golden/stage2_ops"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.3.2"
NEGATIVE_DIRECTORY = OUTPUT_DIRECTORY / "negative"
OUTPUT_FEATURES, INPUT_FEATURES = 640, 256
TWO_BIT_SLOT_BY_TERNARY_CODE = {0: 0b00, 1: 0b01, -1: 0b10}


def _read(file_name: str) -> bytes:
    return (OP_VECTOR_DIRECTORY / file_name).read_bytes()


def _layer_from_packed_and_scales(packed_bytes: bytes) -> object:
    packed = np.frombuffer(packed_bytes, dtype=np.uint8)
    codes = unpack_two_bit_slots_into_ternary_codes(packed, OUTPUT_FEATURES * INPUT_FEATURES)
    scales = np.frombuffer(_read("lut_w1_layer0_group_scales_q88_uint16.bin"), dtype="<u2").astype(np.int64)
    return make_ternary_linear_layer(codes.reshape(OUTPUT_FEATURES, INPUT_FEATURES).astype(np.int64),
                                     scales.reshape(OUTPUT_FEATURES, INPUT_FEATURES // 128))


def flip_one_ternary_code_with_largest_input(packed_bytes: bytes) -> tuple[bytes, dict]:
    """Changes the code of row 0 at the input with the largest int8 activation, so the output must move."""
    input_q16 = np.frombuffer(_read("rmsnorm_expected_output_q16_int32.bin"), dtype="<i4").astype(np.int64)
    input_int8, _ = quantize_input_vector_to_int8_q16(input_q16)
    input_index = int(np.argmax(np.abs(input_int8)))
    packed = bytearray(packed_bytes)
    byte_index, slot = input_index // 4, input_index % 4
    current_code = unpack_two_bit_slots_into_ternary_codes(np.frombuffer(bytes(packed[byte_index:byte_index + 1]), np.uint8), 4)[slot]
    new_code = 0 if current_code != 0 else 1
    packed[byte_index] = (packed[byte_index] & ~(0b11 << (2 * slot))) | (TWO_BIT_SLOT_BY_TERNARY_CODE[int(new_code)] << (2 * slot))
    return bytes(packed), {"row": 0, "input_index": input_index, "code_before": int(current_code), "code_after": int(new_code)}


def main() -> None:
    manifest_vectors = json.loads((OP_VECTOR_DIRECTORY / "manifest.json").read_text())
    packed_bytes = _read("lut_w1_layer0_weights_packed_2bit.bin")
    input_bytes = _read("rmsnorm_expected_output_q16_int32.bin")
    expected_bytes = _read("lut_w1_layer0_expected_output_q16_int32.bin")
    scale_bytes = _read("lut_w1_layer0_group_scales_q88_uint16.bin")
    input_q16 = np.frombuffer(input_bytes, dtype="<i4").astype(np.int64)
    _, activation_scale_q16 = quantize_input_vector_to_int8_q16(input_q16)
    golden_output = run_ternary_linear_with_group_scales_q16(input_q16, _layer_from_packed_and_scales(packed_bytes))
    if golden_output.astype("<i4").tobytes() != expected_bytes:
        raise ValueError("reference output does not equal the committed golden vector")

    flipped_packed_bytes, flip_description = flip_one_ternary_code_with_largest_input(packed_bytes)
    flipped_output = run_ternary_linear_with_group_scales_q16(input_q16, _layer_from_packed_and_scales(flipped_packed_bytes))
    changed_output_count = int(np.count_nonzero(flipped_output != golden_output))
    if changed_output_count == 0:
        raise ValueError("negative control is void: the flipped code does not change the reference output")

    for directory, weight_payload in ((OUTPUT_DIRECTORY, packed_bytes), (NEGATIVE_DIRECTORY, flipped_packed_bytes)):
        directory.mkdir(parents=True, exist_ok=True)
        for appvar_name, payload in (("LTOPIN", input_bytes), ("LTOPW", weight_payload), ("LTOPS", scale_bytes),
                                     ("LTOPGO", expected_bytes)):
            convert_raw_bytes_to_archived_appvar(payload, appvar_name, directory)

    manifest = {
        "program": "S2LUTOP",
        "measurement_label": "host-int (golden) for CEmu-standin-rom runs",
        "layer": "layer0.w1",
        "input_features": INPUT_FEATURES,
        "output_features": OUTPUT_FEATURES,
        "golden_outputs_fnv1a32": fnv1a_32(expected_bytes),
        "activation_scale_q16": int(activation_scale_q16),
        "golden_outputs_fnv1a32_from_op_manifest": manifest_vectors["files"]["lut_w1_layer0_expected_output_q16_int32.bin"]["fnv1a32"],
        "negative_control": {**flip_description, "reference_outputs_changed": changed_output_count},
        "appvars": {"LTOPIN": len(input_bytes), "LTOPW": len(packed_bytes), "LTOPS": len(scale_bytes), "LTOPGO": len(expected_bytes)},
    }
    if manifest["golden_outputs_fnv1a32"] != manifest["golden_outputs_fnv1a32_from_op_manifest"]:
        raise ValueError("hash of recomputed golden outputs differs from the op manifest")
    (OUTPUT_DIRECTORY / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

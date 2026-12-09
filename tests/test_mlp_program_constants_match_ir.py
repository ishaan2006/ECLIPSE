"""The calculator program MLPINF hardcodes the requantization constants and the weight blob offsets (P2-T04).

This test reads calc/infer_mnist_int8_mlp/src/main.c and checks every hardcoded value against the frozen IR.
A retrain that changes the IR without updating the C file fails here, not on the calculator.
"""

import json
import re
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
PROGRAM_SOURCE_PATH = REPOSITORY_ROOT / "calc/infer_mnist_int8_mlp/src/main.c"
IR_JSON_PATH = REPOSITORY_ROOT / "models/mnist_int8_mlp/mnist_int8_mlp.eclipse.json"


def _define_value(source_text: str, macro_name: str) -> int:
    match = re.search(rf"#define {macro_name} (\d+)", source_text)
    if match is None:
        raise AssertionError(f"{macro_name} not defined in {PROGRAM_SOURCE_PATH.name}")
    return int(match.group(1))


def test_requantization_constants_match_frozen_ir():
    source_text = PROGRAM_SOURCE_PATH.read_text()
    model_metadata = json.loads(IR_JSON_PATH.read_text())
    for layer_number, layer_index in ((1, 0), (2, 1)):
        requantization = model_metadata["layers"][layer_index]["requantization"]
        assert _define_value(source_text, f"REQUANT_LAYER_{layer_number}_MULTIPLIER") == requantization["multiplier_uint8"]
        assert _define_value(source_text, f"REQUANT_LAYER_{layer_number}_SHIFT_BITS") == requantization["shift_bits"]


def test_weight_blob_offsets_match_frozen_ir():
    source_text = PROGRAM_SOURCE_PATH.read_text()
    model_metadata = json.loads(IR_JSON_PATH.read_text())
    expected_offsets = [layer["tensors"][0]["blob_offset_bytes"] for layer in model_metadata["layers"]]
    assert _define_value(source_text, "WEIGHTS_LAYER_1_OFFSET_BYTES") == expected_offsets[0]
    assert _define_value(source_text, "WEIGHTS_LAYER_2_OFFSET_BYTES") == expected_offsets[1]
    assert _define_value(source_text, "WEIGHTS_LAYER_3_OFFSET_BYTES") == expected_offsets[2]

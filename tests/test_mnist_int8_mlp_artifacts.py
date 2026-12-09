"""Checks the frozen INT8 MNIST MLP artifacts (P2-T02): IR validity, golden vectors, and bit-exactness.

These tests read committed files only. They do not train anything.
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from reference.fnv1a_32 import fnv1a_32
from reference.int8_mlp_reference import run_int8_mlp_forward_for_one_image
from reference.validate_eclipse_ir import (
    load_validated_eclipse_ir,
    read_tensor_as_numpy,
    validate_eclipse_ir,
)

MODEL_DIRECTORY = Path(__file__).resolve().parent.parent / "models" / "mnist_int8_mlp"
IR_JSON_PATH = MODEL_DIRECTORY / "mnist_int8_mlp.eclipse.json"
IR_BLOB_PATH = MODEL_DIRECTORY / "mnist_int8_mlp.eclipse.bin"
GOLDEN_DIRECTORY = MODEL_DIRECTORY / "golden"


def _load_model_and_weights():
    model_metadata, blob = load_validated_eclipse_ir(IR_JSON_PATH, IR_BLOB_PATH)
    weights = [read_tensor_as_numpy(blob, layer["tensors"][0]) for layer in model_metadata["layers"]]
    return model_metadata, weights


def _run_integer_model(inputs_uint8: np.ndarray, model_metadata: dict, weights: list[np.ndarray]):
    requantization = [
        (layer["requantization"]["multiplier_uint8"], layer["requantization"]["shift_bits"])
        for layer in model_metadata["layers"][:2]
    ]
    hidden_1_outputs, hidden_2_outputs, logits = [], [], []
    for pixels in inputs_uint8:
        hidden_1, hidden_2, logit_accumulators = run_int8_mlp_forward_for_one_image(pixels, weights, requantization)
        hidden_1_outputs.append(hidden_1)
        hidden_2_outputs.append(hidden_2)
        logits.append(logit_accumulators.astype("<i4"))
    return np.stack(hidden_1_outputs), np.stack(hidden_2_outputs), np.stack(logits)


def test_frozen_ir_passes_validator():
    model_metadata, blob = load_validated_eclipse_ir(IR_JSON_PATH, IR_BLOB_PATH)
    validate_eclipse_ir(model_metadata, len(blob))
    assert [layer["input_shape"] for layer in model_metadata["layers"]] == [[256], [64], [64]]
    assert [layer["output_shape"] for layer in model_metadata["layers"]] == [[64], [64], [10]]


def test_validator_rejects_tensor_range_past_end_of_blob():
    model_metadata, blob = load_validated_eclipse_ir(IR_JSON_PATH, IR_BLOB_PATH)
    broken_metadata = copy.deepcopy(model_metadata)
    broken_metadata["layers"][2]["tensors"][0]["blob_offset_bytes"] += 4
    with pytest.raises(ValueError, match="exceeds blob"):
        validate_eclipse_ir(broken_metadata, len(blob))


def test_validator_rejects_requantization_multiplier_outside_range():
    model_metadata, blob = load_validated_eclipse_ir(IR_JSON_PATH, IR_BLOB_PATH)
    broken_metadata = copy.deepcopy(model_metadata)
    broken_metadata["layers"][0]["requantization"]["multiplier_uint8"] = 256
    with pytest.raises(ValueError, match="multiplier_uint8"):
        validate_eclipse_ir(broken_metadata, len(blob))


def test_golden_files_match_manifest_hashes():
    manifest = json.loads((GOLDEN_DIRECTORY / "manifest.json").read_text())
    for file_name, expected in manifest["files"].items():
        file_bytes = (GOLDEN_DIRECTORY / file_name).read_bytes()
        assert len(file_bytes) == expected["bytes"], file_name
        assert hashlib.sha256(file_bytes).hexdigest() == expected["sha256"], file_name


def test_integer_model_reproduces_golden_hidden_and_logit_bytes_exactly():
    manifest = json.loads((GOLDEN_DIRECTORY / "manifest.json").read_text())
    number_of_cases = manifest["number_of_cases"]
    inputs = np.frombuffer((GOLDEN_DIRECTORY / "inputs_uint8_100x256.bin").read_bytes(), dtype=np.uint8)
    inputs = inputs.reshape(number_of_cases, 256)
    model_metadata, weights = _load_model_and_weights()
    hidden_1, hidden_2, logits = _run_integer_model(inputs, model_metadata, weights)

    expected_hidden_1 = np.frombuffer((GOLDEN_DIRECTORY / "hidden_1_uint8_100x64.bin").read_bytes(), dtype=np.uint8)
    expected_hidden_2 = np.frombuffer((GOLDEN_DIRECTORY / "hidden_2_uint8_100x64.bin").read_bytes(), dtype=np.uint8)
    expected_logits = np.frombuffer((GOLDEN_DIRECTORY / "logits_int32_100x10.bin").read_bytes(), dtype="<i4")
    assert np.array_equal(hidden_1.reshape(-1), expected_hidden_1)
    assert np.array_equal(hidden_2.reshape(-1), expected_hidden_2)
    assert np.array_equal(logits.reshape(-1), expected_logits)

    per_case_hashes = [fnv1a_32(row.tobytes()) for row in logits]
    assert per_case_hashes == manifest["logits_output_fnv1a32_per_case"]
    assert [int(np.argmax(row)) for row in logits] == manifest["predicted_classes"]

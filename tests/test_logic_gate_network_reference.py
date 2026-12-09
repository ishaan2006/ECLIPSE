"""Tests for the byte-level logic gate network reference (P2-T05) and its frozen artifacts.

The frozen-artifact tests read committed files only (models/mnist_logic_gate_network/).
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from reference.logic_gate_network_reference import (
    FALSE_BYTE,
    TRUE_BYTE,
    apply_gate_function_bytes,
    binarize_pixels_to_thermometer_bytes,
    class_true_counts_from_output_bytes,
    evaluate_gate_network_on_signal_bytes,
)

MODEL_DIRECTORY = Path(__file__).resolve().parent.parent / "models" / "mnist_logic_gate_network"

# Expected truth tables, written from the manual's table (P2-T05) as boolean functions of (a, b).
EXPECTED_TRUTH_FUNCTIONS = [
    lambda a, b: False,
    lambda a, b: a and b,
    lambda a, b: a and not b,
    lambda a, b: a,
    lambda a, b: (not a) and b,
    lambda a, b: b,
    lambda a, b: a != b,
    lambda a, b: a or b,
    lambda a, b: not (a or b),
    lambda a, b: a == b,
    lambda a, b: not b,
    lambda a, b: a or (not b),
    lambda a, b: not a,
    lambda a, b: (not a) or b,
    lambda a, b: not (a and b),
    lambda a, b: True,
]


@pytest.mark.parametrize("function_index", range(16))
def test_byte_gate_functions_match_boolean_truth_tables(function_index):
    for a_bit in (False, True):
        for b_bit in (False, True):
            a_byte = np.array([TRUE_BYTE if a_bit else FALSE_BYTE], dtype=np.uint8)
            b_byte = np.array([TRUE_BYTE if b_bit else FALSE_BYTE], dtype=np.uint8)
            result = apply_gate_function_bytes(function_index, a_byte, b_byte)[0]
            expected = TRUE_BYTE if EXPECTED_TRUTH_FUNCTIONS[function_index](a_bit, b_bit) else FALSE_BYTE
            assert result == expected, (function_index, a_bit, b_bit)


def test_thermometer_binarization_thresholds_and_order():
    pixels = np.zeros((1, 256), dtype=np.uint8)
    pixels[0, 0] = 0
    pixels[0, 1] = 64
    pixels[0, 2] = 127
    pixels[0, 3] = 128
    pixels[0, 4] = 192
    pixels[0, 5] = 255
    signal_bytes = binarize_pixels_to_thermometer_bytes(pixels)[0]
    assert signal_bytes.shape == (768,)
    assert list(signal_bytes[0:3]) == [0, 0, 0]
    assert list(signal_bytes[3:6]) == [0xFF, 0, 0]
    assert list(signal_bytes[6:9]) == [0xFF, 0, 0]
    assert list(signal_bytes[9:12]) == [0xFF, 0xFF, 0]
    assert list(signal_bytes[12:15]) == [0xFF, 0xFF, 0xFF]
    assert list(signal_bytes[15:18]) == [0xFF, 0xFF, 0xFF]


def test_tiny_hand_checked_network_produces_expected_outputs():
    # Gate 0 = AND(signal 0, signal 3), gate 1 = XOR(signal 0, signal 3), one layer of two gates.
    # Signal 0 is pixel 0's first bit, true for pixel 255. Signal 3 is pixel 1's first bit, false for pixel 0.
    gate_function_indices = np.array([1, 6], dtype=np.uint8)
    input_a = np.array([0, 0], dtype=np.int64)
    input_b = np.array([3, 3], dtype=np.int64)
    pixels = np.zeros((1, 256), dtype=np.uint8)
    pixels[0, 0] = 255
    signal_bytes = binarize_pixels_to_thermometer_bytes(pixels)
    output = evaluate_gate_network_on_signal_bytes(gate_function_indices, input_a, input_b, (2,), signal_bytes)
    assert list(output[0]) == [FALSE_BYTE, TRUE_BYTE]


def test_rejects_signal_bytes_that_are_not_0x00_or_0xff():
    gate_function_indices = np.array([1], dtype=np.uint8)
    with pytest.raises(ValueError, match="only 0x00 or 0xFF"):
        evaluate_gate_network_on_signal_bytes(
            gate_function_indices,
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int64),
            (1,),
            np.full((1, 768), 1, dtype=np.uint8),
        )


def test_class_counts_split_outputs_into_equal_groups():
    output_bytes = np.array([[TRUE_BYTE, FALSE_BYTE, TRUE_BYTE, FALSE_BYTE]], dtype=np.uint8)
    counts = class_true_counts_from_output_bytes(output_bytes, 2)
    assert counts.tolist() == [[1, 1]]


def _read_gate_records(gate_bytes: bytes):
    record_count = len(gate_bytes) // 5
    records = np.frombuffer(gate_bytes, dtype=np.uint8).reshape(record_count, 5)
    function_indices = records[:, 0].copy()
    input_a = records[:, 1:3].copy().view("<u2").reshape(-1).astype(np.int64)
    input_b = records[:, 3:5].copy().view("<u2").reshape(-1).astype(np.int64)
    return function_indices, input_a, input_b


def test_frozen_gate_file_matches_summary_hash_and_size():
    summary = json.loads((MODEL_DIRECTORY / "training_summary.json").read_text())
    gate_bytes = (MODEL_DIRECTORY / "mnist_logic_gate_network.gates.bin").read_bytes()
    assert hashlib.sha256(gate_bytes).hexdigest() == summary["gate_bin_sha256"]
    assert len(gate_bytes) == 5 * sum(summary["gates_per_layer"])


def test_frozen_gate_network_reproduces_golden_class_counts_bit_exactly():
    summary = json.loads((MODEL_DIRECTORY / "training_summary.json").read_text())
    manifest = json.loads((MODEL_DIRECTORY / "golden" / "manifest.json").read_text())
    gate_bytes = (MODEL_DIRECTORY / "mnist_logic_gate_network.gates.bin").read_bytes()
    function_indices, input_a, input_b = _read_gate_records(gate_bytes)
    cases = manifest["number_of_cases"]
    pixels = np.frombuffer((MODEL_DIRECTORY / "golden" / "inputs_pixels_uint8_100x256.bin").read_bytes(),
                           dtype=np.uint8).reshape(cases, 256)
    expected_counts = np.frombuffer((MODEL_DIRECTORY / "golden" / "class_true_counts_uint16_le_100x10.bin").read_bytes(),
                                    dtype="<u2").reshape(cases, 10).astype(np.int64)
    output_bytes = evaluate_gate_network_on_signal_bytes(
        function_indices, input_a, input_b, tuple(summary["gates_per_layer"]),
        binarize_pixels_to_thermometer_bytes(pixels),
    )
    counts = class_true_counts_from_output_bytes(output_bytes, 10)
    assert np.array_equal(counts, expected_counts)
    assert counts.argmax(axis=1).tolist() == manifest["predicted_classes"]

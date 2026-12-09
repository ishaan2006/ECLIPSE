"""P4-T10.1: host checks for the per-layer kernel ladder generator (no emulator)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
GENERATOR_PATH = REPOSITORY_ROOT / "experiments/E010_cost_based_kernel_selection/source/make_layer_shapes_appvars.py"


def load_generator_module():
    specification = importlib.util.spec_from_file_location("make_layer_shapes_appvars", GENERATOR_PATH)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_layer_shapes_are_the_fourteen_unique_mnist_and_e009_shapes():
    generator = load_generator_module()
    assert len(generator.LAYER_SHAPES) == 14
    assert len(set(generator.LAYER_SHAPES)) == 14
    for shape in [(256, 64), (64, 64), (64, 10), (256, 16), (16, 10), (24, 10), (64, 32)]:
        assert shape in generator.LAYER_SHAPES


def test_every_layer_fits_the_int8_accumulator_bound():
    generator = load_generator_module()
    for number_of_inputs, number_of_outputs in generator.LAYER_SHAPES:
        worst_case_accumulator = number_of_inputs * 128 * 255
        assert worst_case_accumulator < generator.ACCUMULATOR_BOUND_SIGNED_24_BIT, (number_of_inputs, number_of_outputs)


def test_activation_vector_is_uint8_and_follows_the_documented_formula():
    generator = load_generator_module()
    activations = generator.build_activation_vector_uint8(12, shape_index=3)
    assert activations.dtype == np.uint8
    expected = [(i * 73 + 3 * 29 + (i >> 2) * 17) & 0xFF for i in range(12)]
    assert activations.tolist() == expected


def test_weight_offsets_are_contiguous_and_total_matches_appvar_payload():
    generator = load_generator_module()
    layers, total_weight_bytes = generator.build_all_layers()
    running_offset = 0
    for layer in layers:
        assert layer["weight_offset_bytes"] == running_offset
        running_offset += layer["number_of_inputs"] * layer["number_of_outputs"]
    assert total_weight_bytes == running_offset == 61856
    assert total_weight_bytes <= 65512  # one AppVar holds at most about 65,512 bytes (FACTS)


def test_expected_accumulator_hash_matches_a_hand_computed_one_row_layer():
    generator = load_generator_module()
    weights = np.array([[1, -2, 3]], dtype=np.int8)
    activations = np.array([10, 20, 30], dtype=np.uint8)
    accumulators = generator.compute_expected_accumulators_int32(weights, activations)
    assert accumulators.tolist() == [1 * 10 - 2 * 20 + 3 * 30]
    from reference.fnv1a_32 import fnv1a_32
    assert fnv1a_32(accumulators.astype("<i4").tobytes()) == fnv1a_32((60).to_bytes(4, "little"))


def test_accumulator_outside_bound_is_rejected(monkeypatch):
    # No layer in LAYER_SHAPES can reach 2^23 (256 * 128 * 255 < 2^23), so the bound is lowered for this check only.
    generator = load_generator_module()
    monkeypatch.setattr(generator, "ACCUMULATOR_BOUND_SIGNED_24_BIT", 100)
    weights = np.full((1, 4), 10, dtype=np.int8)
    activations = np.full(4, 10, dtype=np.uint8)
    with pytest.raises(OverflowError):
        generator.compute_expected_accumulators_int32(weights, activations)

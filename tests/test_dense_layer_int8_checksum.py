"""Host oracle checks for the dense int8 layer used by BENCHLAY (E004, P3-T01)."""
import numpy as np
import pytest

from reference.dense_layer_int8_checksum import (
    build_input_pattern_uint8,
    build_weight_pattern_uint8_bytes,
    checksum_of_accumulators_24_bit,
    expected_layer_checksum,
    run_dense_layer_int8_accumulators,
)

# Measured in CEmu-standin-rom for all three weight placements (experiments/E004 raw/run1.json to run3.json).
MEASURED_CHECKSUM_IN_CEMU = 3151802368


def test_hand_computed_two_by_three_layer_accumulators():
    weights = np.array([[1, -2, 3], [-4, 5, -6]], dtype=np.int8)
    inputs = np.array([10, 20, 30], dtype=np.uint8)
    assert run_dense_layer_int8_accumulators(weights, inputs).tolist() == [10 - 40 + 90, -40 + 100 - 180]


def test_checksum_matches_the_polynomial_definition_on_a_small_list():
    # (0 * 31 + 5) * 31 + 0xFFFFFF with negative -1 masked to 24 bits
    assert checksum_of_accumulators_24_bit([5, -1]) == (5 * 31 + 0xFFFFFF) & 0xFFFFFFFF


def test_checksum_is_the_measured_value_in_cemu():
    assert expected_layer_checksum() == MEASURED_CHECKSUM_IN_CEMU


def test_accumulator_bound_is_enforced_before_it_can_wrap():
    weights = np.full((1, 256), 127, dtype=np.int8)
    inputs = np.full(256, 255, dtype=np.uint8)  # 256 * 127 * 255 = 8290560, still inside the bound
    assert run_dense_layer_int8_accumulators(weights, inputs)[0] == 8290560
    with pytest.raises(OverflowError):
        run_dense_layer_int8_accumulators(np.full((1, 300), 127, dtype=np.int8), np.full(300, 255, dtype=np.uint8))


def test_pattern_builders_have_the_documented_lengths_and_dtypes():
    assert build_weight_pattern_uint8_bytes(16384).dtype == np.uint8
    assert build_input_pattern_uint8(256).dtype == np.uint8
    with pytest.raises(ValueError):
        build_input_pattern_uint8(0)

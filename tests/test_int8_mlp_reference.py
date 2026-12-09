"""P2-T03 checks for reference/int8_mlp_reference.py: hand-computed values, bounds and FAIL_FAST errors."""
import numpy as np
import pytest

from reference.int8_mlp_reference import (
    MAXIMUM_INPUT_FEATURES_FOR_24_BIT_ACCUMULATOR,
    classify_by_argmax_first_maximum_wins,
    run_int8_dense_layer_with_requantization,
    run_int8_final_dense_layer_accumulators,
)


def test_hand_computed_dense_layer_with_rounding_and_relu():
    weights = np.array([[1, -2, 3], [0, 4, -1]], dtype=np.int8)
    inputs = np.array([10, 20, 30], dtype=np.uint8)
    # accumulators: 10 - 40 + 90 = 60 and 0 + 80 - 30 = 50; (60 + 1) >> 1 = 30 and (50 + 1) >> 1 = 25
    output = run_int8_dense_layer_with_requantization(inputs, weights, requant_multiplier_uint8=1, requant_shift_bits=1, apply_relu=True)
    assert output.dtype == np.uint8
    assert output.tolist() == [30, 25]


def test_negative_accumulator_is_floored_by_arithmetic_shift_then_clamped_by_relu():
    weights = np.array([[-1, 0, 0]], dtype=np.int8)
    inputs = np.array([5, 0, 0], dtype=np.uint8)
    # accumulator -5: (-5 + 1) >> 1 = -2 (arithmetic shift), clamped to 0
    assert run_int8_dense_layer_with_requantization(inputs, weights, 1, 1, apply_relu=True).tolist() == [0]
    assert run_int8_dense_layer_with_requantization(inputs, weights, 1, 1, apply_relu=False).tolist() == [0]


def test_upper_clamp_to_255():
    weights = np.array([[127]], dtype=np.int8)
    inputs = np.array([255], dtype=np.uint8)
    assert run_int8_dense_layer_with_requantization(inputs, weights, 255, 1, apply_relu=True).tolist() == [255]


def test_final_layer_returns_exact_int64_accumulators():
    weights = np.array([[1, -2, 3], [0, 4, -1]], dtype=np.int8)
    inputs = np.array([10, 20, 30], dtype=np.uint8)
    accumulators = run_int8_final_dense_layer_accumulators(inputs, weights)
    assert accumulators.dtype == np.int64
    assert accumulators.tolist() == [60, 50]


def test_largest_allowed_input_count_is_accepted_and_stays_in_24_bit_range():
    count = MAXIMUM_INPUT_FEATURES_FOR_24_BIT_ACCUMULATOR
    weights = np.full((1, count), 127, dtype=np.int8)
    inputs = np.full(count, 255, dtype=np.uint8)
    accumulators = run_int8_final_dense_layer_accumulators(inputs, weights)
    assert accumulators[0] == count * 255 * 127
    assert accumulators[0] < 2**23


def test_one_more_input_than_the_bound_is_rejected():
    count = MAXIMUM_INPUT_FEATURES_FOR_24_BIT_ACCUMULATOR + 1
    with pytest.raises(ValueError, match="24-bit accumulator bound"):
        run_int8_final_dense_layer_accumulators(np.zeros(count, np.uint8), np.zeros((1, count), np.int8))


@pytest.mark.parametrize(
    "inputs, weights",
    [
        (np.zeros(3, np.int8), np.zeros((1, 3), np.int8)),
        (np.zeros(3, np.uint8), np.zeros((1, 3), np.uint8)),
    ],
)
def test_wrong_dtypes_are_rejected(inputs, weights):
    with pytest.raises(ValueError, match="wrong dtypes"):
        run_int8_dense_layer_with_requantization(inputs, weights, 1, 1, apply_relu=True)


def test_input_length_must_match_weight_columns():
    with pytest.raises(ValueError, match="does not match"):
        run_int8_dense_layer_with_requantization(np.zeros(4, np.uint8), np.zeros((1, 3), np.int8), 1, 1, True)


@pytest.mark.parametrize("multiplier, shift", [(0, 1), (256, 1), (1, 0), (1, 32)])
def test_requant_parameters_outside_range_are_rejected(multiplier, shift):
    with pytest.raises(ValueError):
        run_int8_dense_layer_with_requantization(np.zeros(3, np.uint8), np.zeros((1, 3), np.int8), multiplier, shift, True)


def test_argmax_first_maximum_wins_on_ties():
    assert classify_by_argmax_first_maximum_wins(np.array([3, 7, 7, 1], dtype=np.int64)) == 1


def test_argmax_rejects_empty_scores():
    with pytest.raises(ValueError):
        classify_by_argmax_first_maximum_wins(np.array([], dtype=np.int64))

"""P4-T06.2: ternary group quantizer, hand-computed cases and the straight-through gradient (host only)."""

import numpy as np
import pytest
import torch

from reference.ternary_group_quantizer import (
    dequantize_ternary_groups_numpy,
    quantize_weight_matrix_to_ternary_groups_numpy,
    ternary_group_straight_through_quantize,
)


def test_hand_computed_group_of_four():
    # mean(|w|) = (0.1 + 0.3 + 0.0 + 0.6) / 4 = 0.25; w / scale = [0.4, -1.2, 0, 2.4] -> round, clamp -> [0, -1, 0, 1]
    codes, scales = quantize_weight_matrix_to_ternary_groups_numpy(np.array([[0.1, -0.3, 0.0, 0.6]]), group_size=4)
    assert codes.tolist() == [[0, -1, 0, 1]]
    assert scales.tolist() == [[0.25]]


def test_two_groups_get_their_own_scales():
    weights = np.array([[1.0, 1.0, 0.1, -0.1]])
    codes, scales = quantize_weight_matrix_to_ternary_groups_numpy(weights, group_size=2)
    assert scales.tolist() == [[1.0, 0.1]]
    assert codes.tolist() == [[1, 1, 1, -1]]


def test_all_zero_group_gets_zero_code_and_zero_scale():
    codes, scales = quantize_weight_matrix_to_ternary_groups_numpy(np.zeros((1, 2)), group_size=2)
    assert codes.tolist() == [[0, 0]] and scales.tolist() == [[0.0]]


def test_dequantized_values_are_code_times_scale():
    weights = np.array([[0.1, -0.3, 0.0, 0.6]])
    codes, scales = quantize_weight_matrix_to_ternary_groups_numpy(weights, group_size=4)
    assert dequantize_ternary_groups_numpy(codes, scales, group_size=4).tolist() == [[0.0, -0.25, 0.0, 0.25]]


def test_codes_are_always_ternary():
    random_generator = np.random.default_rng(7)
    codes, _ = quantize_weight_matrix_to_ternary_groups_numpy(random_generator.normal(size=(16, 256)), group_size=128)
    assert set(np.unique(codes).tolist()) <= {-1, 0, 1}


@pytest.mark.parametrize("bad_shape, group_size", [((2, 6), 4), ((2, 4), 0)])
def test_bad_group_size_is_rejected(bad_shape, group_size):
    with pytest.raises(ValueError):
        quantize_weight_matrix_to_ternary_groups_numpy(np.zeros(bad_shape), group_size=group_size)


def test_straight_through_forward_matches_numpy_and_gradient_is_identity_inside_range():
    weights = torch.tensor([[0.1, -0.3, 0.0, 0.6]], dtype=torch.float64, requires_grad=True)
    quantized = ternary_group_straight_through_quantize(weights, 4)
    expected_codes, expected_scales = quantize_weight_matrix_to_ternary_groups_numpy(weights.detach().numpy(), 4)
    np.testing.assert_allclose(quantized.detach().numpy(), dequantize_ternary_groups_numpy(expected_codes, expected_scales, 4))
    quantized.sum().backward()
    # normalized = w / 0.25 = [0.4, -1.2, 0, 2.4]: inside |x| <= 1 only for the first and third entries
    assert weights.grad.tolist() == [[1.0, 0.0, 1.0, 0.0]]

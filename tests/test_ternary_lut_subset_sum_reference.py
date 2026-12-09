"""Checks the ternary subset-sum LUT reference against hand-computed values and the direct integer dot product (E007)."""
import numpy as np
import pytest

from reference.ternary_lut_subset_sum_reference import (
    build_subset_sum_tables,
    encode_ternary_codes_as_plus_and_minus_masks,
    run_ternary_dense_layer_direct_integer_dot_product,
    run_ternary_dense_layer_with_subset_sum_lookup_tables,
)


def test_subset_sum_table_hand_example():
    tables = build_subset_sum_tables(np.array([1, 2, 4, 8], dtype=np.uint8), 4)
    assert tables.shape == (1, 16)
    assert tables[0, 0b0000] == 0
    assert tables[0, 0b0101] == 1 + 4
    assert tables[0, 0b1111] == 15


def test_lut_matches_hand_computed_ternary_dot_product():
    codes = np.array([[1, -1, 0, 1], [0, 0, -1, -1]], dtype=np.int64)
    activations = np.array([10, 20, 30, 40], dtype=np.uint8)
    plus, minus = encode_ternary_codes_as_plus_and_minus_masks(codes, 4)
    assert run_ternary_dense_layer_with_subset_sum_lookup_tables(activations, plus, minus, 4).tolist() == [10 - 20 + 40, -30 - 40]


@pytest.mark.parametrize("group_size", [2, 3, 4, 5])
def test_lut_equals_direct_integer_dot_product_on_random_ternary_layers(group_size):
    generator = np.random.default_rng(7)
    inputs = 60 if group_size in (3, 5) else 64
    inputs = inputs - inputs % group_size
    codes = generator.integers(-1, 2, size=(9, inputs))
    activations = generator.integers(0, 256, size=inputs).astype(np.uint8)
    plus, minus = encode_ternary_codes_as_plus_and_minus_masks(codes, group_size)
    lut = run_ternary_dense_layer_with_subset_sum_lookup_tables(activations, plus, minus, group_size)
    direct = run_ternary_dense_layer_direct_integer_dot_product(activations, codes)
    assert np.array_equal(lut, direct)


def test_invalid_codes_and_group_sizes_are_rejected():
    with pytest.raises(ValueError):
        encode_ternary_codes_as_plus_and_minus_masks(np.array([[2, 0, 0, 0]]), 4)
    with pytest.raises(ValueError):
        encode_ternary_codes_as_plus_and_minus_masks(np.array([[1, 0, 0]]), 2)
    with pytest.raises(ValueError):
        build_subset_sum_tables(np.zeros(4, dtype=np.uint8), 7)

"""P4-T06.1: FWHT correctness and the Hadamard rotation identity (float64, host only)."""

import numpy as np
import pytest

from reference.fast_walsh_hadamard_transform import (
    fast_walsh_hadamard_transform_in_place,
    walsh_hadamard_matrix_unnormalized,
)


@pytest.mark.parametrize("size", [1, 2, 8, 64, 256])
def test_fwht_equals_dense_hadamard_product(size):
    random_generator = np.random.default_rng(size)
    values = random_generator.normal(size=size)
    expected = walsh_hadamard_matrix_unnormalized(size) @ values
    actual = fast_walsh_hadamard_transform_in_place(values.copy())
    np.testing.assert_allclose(actual, expected, atol=1e-10)


@pytest.mark.parametrize("input_size, output_size", [(8, 5), (64, 32), (256, 64)])
def test_rotated_weights_reproduce_the_dense_product_in_float64(input_size, output_size):
    random_generator = np.random.default_rng(input_size * 1000 + output_size)
    weights = random_generator.normal(size=(output_size, input_size))
    activations = random_generator.normal(size=input_size)
    random_signs = random_generator.choice([-1.0, 1.0], size=input_size)  # the fixed vector D, saved in a real run
    hadamard = walsh_hadamard_matrix_unnormalized(input_size)
    rotated_weights = weights @ np.diag(random_signs) @ hadamard.T / input_size
    rotated_activations = fast_walsh_hadamard_transform_in_place(random_signs * activations)
    np.testing.assert_allclose(rotated_weights @ rotated_activations, weights @ activations, atol=1e-10)


def test_non_power_of_two_length_is_rejected():
    with pytest.raises(ValueError, match="not a power of two"):
        fast_walsh_hadamard_transform_in_place(np.zeros(6))


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="not a power of two"):
        fast_walsh_hadamard_transform_in_place(np.zeros(0))


def test_two_dimensional_input_is_rejected():
    with pytest.raises(ValueError, match="1-D"):
        fast_walsh_hadamard_transform_in_place(np.zeros((4, 4)))

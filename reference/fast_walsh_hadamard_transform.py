"""P4-T06.1: unnormalized fast Walsh-Hadamard transform (FWHT), host reference. Only additions and subtractions.

Used by the Hadamard arm (E016): for a matrix W with input size n (a power of two) and a fixed random sign vector D,
store W_rotated = W @ diag(D) @ H.T / n and compute z = FWHT(D * x) at run time. Then W_rotated @ z == W @ x exactly
in real arithmetic (because H.T @ H = n * I and D * D = 1).
"""

import numpy as np


def fast_walsh_hadamard_transform_in_place(values):
    """Unnormalized FWHT of a 1-D float64 array, modified in place and returned. len(values) must be a power of two."""
    if not isinstance(values, np.ndarray) or values.ndim != 1:
        raise ValueError(f"values must be a 1-D numpy array, got {type(values).__name__} with ndim {getattr(values, 'ndim', None)}")
    length = values.shape[0]
    if length == 0 or length & (length - 1):
        raise ValueError(f"length {length} is not a power of two")
    half_block_size = 1
    while half_block_size < length:
        for block_start in range(0, length, 2 * half_block_size):
            left_half = values[block_start : block_start + half_block_size].copy()
            right_half = values[block_start + half_block_size : block_start + 2 * half_block_size].copy()
            values[block_start : block_start + half_block_size] = left_half + right_half
            values[block_start + half_block_size : block_start + 2 * half_block_size] = left_half - right_half
        half_block_size *= 2
    return values


def walsh_hadamard_matrix_unnormalized(size):
    """Dense unnormalized Walsh-Hadamard matrix of a power-of-two size (Sylvester construction). Test helper."""
    if size < 1 or size & (size - 1):
        raise ValueError(f"size {size} is not a power of two")
    matrix = np.ones((1, 1))
    while matrix.shape[0] < size:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    return matrix

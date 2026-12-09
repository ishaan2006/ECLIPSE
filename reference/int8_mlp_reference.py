"""Bit-exact integer reference for the INT8 MNIST MLP (P2-T03). Its outputs are the calculator's oracle.

Layer arithmetic, in order:
  accumulator[o] = sum_i weights_int8[o, i] * activations_uint8[i]       (exact, int64 on the host)
  scaled[o]      = (accumulator[o] * requant_multiplier + 2^(shift-1)) >> shift    (arithmetic shift)
  output[o]      = clamp(scaled[o], 0 or -inf, 255) for hidden layers (ReLU then clamp to uint8)

Overflow bound: the calculator keeps accumulators in a signed 24-bit integer, so every accumulator must
satisfy |accumulator| < 2^23. With uint8 inputs (max 255) and int8 weights (max 127), N inputs give at most
N * 255 * 127, which is below 2^23 only when N <= 259. The reference checks both the input count and the
actual accumulators (FAIL_FAST).
"""

import numpy as np

SIGNED_24_BIT_ACCUMULATOR_LIMIT = 2**23
MAXIMUM_INPUT_FEATURES_FOR_24_BIT_ACCUMULATOR = 259


def validate_dense_layer_inputs(
    input_activations_uint8, weights_int8_row_major, requant_multiplier_uint8, requant_shift_bits
):
    if input_activations_uint8.dtype != np.uint8 or weights_int8_row_major.dtype != np.int8:
        raise ValueError("wrong dtypes: inputs must be uint8, weights int8")
    if input_activations_uint8.ndim != 1 or weights_int8_row_major.ndim != 2:
        raise ValueError("inputs must be 1-D and weights 2-D [number_of_outputs, number_of_inputs]")
    number_of_output_features, number_of_input_features = weights_int8_row_major.shape
    if input_activations_uint8.shape[0] != number_of_input_features:
        raise ValueError(
            f"input length {input_activations_uint8.shape[0]} does not match weight columns {number_of_input_features}"
        )
    if number_of_input_features > MAXIMUM_INPUT_FEATURES_FOR_24_BIT_ACCUMULATOR:
        raise ValueError(
            f"{number_of_input_features} inputs exceed the signed 24-bit accumulator bound "
            f"({MAXIMUM_INPUT_FEATURES_FOR_24_BIT_ACCUMULATOR})"
        )
    if not 1 <= requant_multiplier_uint8 <= 255:
        raise ValueError(f"requant_multiplier_uint8 must be in 1..255, got {requant_multiplier_uint8}")
    if not 1 <= requant_shift_bits <= 31:
        raise ValueError(f"requant_shift_bits must be in 1..31, got {requant_shift_bits}")
    return number_of_output_features


def compute_int8_dense_accumulators(input_activations_uint8, weights_int8_row_major):
    """Exact integer accumulators, shape [number_of_outputs], dtype int64. Raises if any leaves 24-bit range."""
    accumulators = weights_int8_row_major.astype(np.int64) @ input_activations_uint8.astype(np.int64)
    if np.any(np.abs(accumulators) >= SIGNED_24_BIT_ACCUMULATOR_LIMIT):
        raise OverflowError("accumulator exceeded signed 24-bit range")
    return accumulators


def run_int8_dense_layer_with_requantization(
    input_activations_uint8: np.ndarray,
    weights_int8_row_major: np.ndarray,
    requant_multiplier_uint8: int,
    requant_shift_bits: int,
    apply_relu: bool,
) -> np.ndarray:
    validate_dense_layer_inputs(
        input_activations_uint8, weights_int8_row_major, requant_multiplier_uint8, requant_shift_bits
    )
    accumulators = compute_int8_dense_accumulators(input_activations_uint8, weights_int8_row_major)
    rounding_offset = 1 << (requant_shift_bits - 1)
    scaled = (accumulators * requant_multiplier_uint8 + rounding_offset) >> requant_shift_bits
    if apply_relu:
        scaled = np.maximum(scaled, 0)
    return np.clip(scaled, 0, 255).astype(np.uint8)


def run_int8_final_dense_layer_accumulators(
    input_activations_uint8: np.ndarray, weights_int8_row_major: np.ndarray
) -> np.ndarray:
    """Output layer: returns the int64 accumulators (no requantization). The class is their argmax."""
    if input_activations_uint8.dtype != np.uint8 or weights_int8_row_major.dtype != np.int8:
        raise ValueError("wrong dtypes: inputs must be uint8, weights int8")
    if weights_int8_row_major.shape[1] > MAXIMUM_INPUT_FEATURES_FOR_24_BIT_ACCUMULATOR:
        raise ValueError(
            f"{weights_int8_row_major.shape[1]} inputs exceed the signed 24-bit accumulator bound"
        )
    return compute_int8_dense_accumulators(input_activations_uint8, weights_int8_row_major)


def classify_by_argmax_first_maximum_wins(output_scores: np.ndarray) -> int:
    """First index of the maximum, matching the calculator's strict '>' comparison loop."""
    if output_scores.ndim != 1 or output_scores.shape[0] == 0:
        raise ValueError("output_scores must be a non-empty 1-D array")
    return int(np.argmax(output_scores))


def run_int8_mlp_forward_for_one_image(
    input_pixels_uint8: np.ndarray,
    weights_per_layer: list,
    requantization_per_hidden_layer: list,
):
    """Runs the 256-64-64-10 MLP on one image. Returns (hidden_1, hidden_2, logit_accumulators).

    requantization_per_hidden_layer: [(multiplier_uint8, shift_bits), (multiplier_uint8, shift_bits)].
    """
    if len(weights_per_layer) != 3 or len(requantization_per_hidden_layer) != 2:
        raise ValueError("this helper expects exactly three dense layers and two requantized hidden layers")
    hidden_1 = run_int8_dense_layer_with_requantization(
        input_pixels_uint8, weights_per_layer[0], *requantization_per_hidden_layer[0], True
    )
    hidden_2 = run_int8_dense_layer_with_requantization(
        hidden_1, weights_per_layer[1], *requantization_per_hidden_layer[1], True
    )
    logits = run_int8_final_dense_layer_accumulators(hidden_2, weights_per_layer[2])
    return hidden_1, hidden_2, logits

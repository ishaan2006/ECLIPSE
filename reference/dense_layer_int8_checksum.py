"""Host oracle for one dense int8 layer used by BENCHLAY (E004, P3-T01).

Bit-exact integer reference: 256 uint8 inputs, 64 int8 weight rows, int64 accumulators that must fit the signed
24-bit range, and the checksum that calc/bench_layer_weight_regions/src/main.c prints as *_out_chk.
"""
import numpy as np

LAYER_INPUT_FEATURES = 256
LAYER_OUTPUT_FEATURES = 64
SIGNED_24_BIT_LIMIT = 1 << 23


def build_weight_pattern_uint8_bytes(number_of_weights):
    if number_of_weights <= 0:
        raise ValueError(f"number_of_weights must be positive, got {number_of_weights}")
    return np.array([(index * 13 + (index >> 8) * 5 + 3) & 0xFF for index in range(number_of_weights)], dtype=np.uint8)


def build_input_pattern_uint8(number_of_inputs):
    if number_of_inputs <= 0:
        raise ValueError(f"number_of_inputs must be positive, got {number_of_inputs}")
    return np.array([(index * 11 + 7) & 0xFF for index in range(number_of_inputs)], dtype=np.uint8)


def run_dense_layer_int8_accumulators(weights_int8_row_major, input_activations_uint8):
    if weights_int8_row_major.dtype != np.int8 or input_activations_uint8.dtype != np.uint8:
        raise ValueError("wrong dtypes: weights must be int8, inputs uint8")
    _, number_of_input_features = weights_int8_row_major.shape
    if input_activations_uint8.shape != (number_of_input_features,):
        raise ValueError(f"input length {input_activations_uint8.shape} does not match {number_of_input_features}")
    accumulators = weights_int8_row_major.astype(np.int64) @ input_activations_uint8.astype(np.int64)
    if np.any(np.abs(accumulators) >= SIGNED_24_BIT_LIMIT):
        raise OverflowError("accumulator exceeded the signed 24-bit range")
    return accumulators


def checksum_of_accumulators_24_bit(accumulators):
    """h = h * 31 + (accumulator & 0xFFFFFF) over the outputs in order, 32-bit wrap (same as the C program)."""
    checksum = 0
    for accumulator in accumulators:
        checksum = (checksum * 31 + (int(accumulator) & 0xFFFFFF)) & 0xFFFFFFFF
    return checksum


def expected_layer_checksum():
    weights = build_weight_pattern_uint8_bytes(LAYER_INPUT_FEATURES * LAYER_OUTPUT_FEATURES).view(np.int8)
    weights = weights.reshape(LAYER_OUTPUT_FEATURES, LAYER_INPUT_FEATURES)
    inputs = build_input_pattern_uint8(LAYER_INPUT_FEATURES)
    return checksum_of_accumulators_24_bit(run_dense_layer_int8_accumulators(weights, inputs))


if __name__ == "__main__":
    print(expected_layer_checksum())

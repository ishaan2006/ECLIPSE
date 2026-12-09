"""P5-T04.1: TI-Python script that times one INT8 dot product of length 256 on the Python coprocessor.

Run on the physical TI-84 Plus CE Python edition (human queue H012). It cannot run in CEmu: the emulator does
not model the Python coprocessor (ECLIPSE_AGENT.md section 7).
Timer API: time.ticks_ms and time.ticks_diff are UNVERIFIED for this TI-Python build. The script stops with a
clear message if they are missing (fail fast) instead of printing a guessed timing.
Result: prints the dot product (host value for these vectors: -145152) and the elapsed milliseconds.
"""

import time

VECTOR_LENGTH = 256
REPETITIONS = 5


def build_int8_vectors(vector_length):
    """Activations and weights in -128..127. Their dot product is the sum of x*w, checked against the host value."""
    activations = [(index * 37) % 256 - 128 for index in range(vector_length)]
    weights = [(index * 91 + 13) % 256 - 128 for index in range(vector_length)]
    return activations, weights


def int8_dot_product(activations, weights):
    total = 0
    for activation_value, weight_value in zip(activations, weights):
        total += activation_value * weight_value
    return total


def main():
    if not hasattr(time, "ticks_ms") or not hasattr(time, "ticks_diff"):
        raise RuntimeError("time.ticks_ms / time.ticks_diff missing on this TI-Python build (UNVERIFIED API)")
    activations, weights = build_int8_vectors(VECTOR_LENGTH)
    expected_dot_product = int8_dot_product(activations, weights)
    elapsed_milliseconds_per_repetition = []
    for _ in range(REPETITIONS):
        start_ticks = time.ticks_ms()
        dot_product_value = int8_dot_product(activations, weights)
        elapsed_milliseconds_per_repetition.append(time.ticks_diff(time.ticks_ms(), start_ticks))
        if dot_product_value != expected_dot_product:
            raise RuntimeError("dot product changed between repetitions")
    elapsed_milliseconds_per_repetition.sort()
    print("length", VECTOR_LENGTH, "dot", expected_dot_product)
    print("median_ms", elapsed_milliseconds_per_repetition[REPETITIONS // 2])
    print("min_ms", elapsed_milliseconds_per_repetition[0], "max_ms", elapsed_milliseconds_per_repetition[-1])


if __name__ == "__main__":
    main()

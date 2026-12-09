"""Integer reference and byte lookup tables for Stage 3 shift requantization."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

SIGNED_24_MINIMUM = -(1 << 23)
SIGNED_24_MAXIMUM = (1 << 23) - 1
SIGNED_INT8_MINIMUM = -128
SIGNED_INT8_MAXIMUM = 127
BYTE_MAXIMUM = 255
TABLE_INPUT_FRACTIONAL_BITS = 4
RELU_SQUARED_OUTPUT_SHIFT = 6
TABLE_INPUTS = range(SIGNED_INT8_MINIMUM, SIGNED_INT8_MAXIMUM + 1)
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def divide_round_half_up_away_from_zero(numerator: int, denominator: int) -> int:
    """Divide by a positive integer and round nearest, with ties away from zero."""
    if type(numerator) is not int:
        raise TypeError("numerator must be a Python int")
    if type(denominator) is not int or denominator <= 0:
        raise ValueError("denominator must be a positive Python int")
    magnitude = abs(numerator)
    rounded_magnitude = (magnitude + denominator // 2) // denominator
    return -rounded_magnitude if numerator < 0 else rounded_magnitude


def requantize_by_power_of_two(value: int, shift_bits: int) -> int:
    """Round a signed 24-bit accumulator after a power-of-two scale shift."""
    if type(value) is not int:
        raise TypeError("value must be a Python int")
    if not SIGNED_24_MINIMUM <= value <= SIGNED_24_MAXIMUM:
        raise ValueError(f"value {value} is outside signed 24-bit range")
    if type(shift_bits) is not int or not 0 <= shift_bits <= 23:
        raise ValueError(f"shift_bits {shift_bits} must be in range 0..23")
    return divide_round_half_up_away_from_zero(value, 1 << shift_bits)


def _round_positive_float_half_up(value: float) -> int:
    return math.floor(value + 0.5)


def build_stage3_activation_tables() -> dict[str, list[int]]:
    """Build 256-entry byte tables from signed-int8 inputs.

    Input values use Q4 for sigmoid and exp. ReLU-squared uses
    round(max(input, 0)^2 / 64), which fits in one unsigned byte.
    The exp input is a softmax logit delta, so positive inputs clamp to zero.
    """
    relu_squared = [
        min(BYTE_MAXIMUM, ((max(value, 0) ** 2) + (1 << (RELU_SQUARED_OUTPUT_SHIFT - 1)))
             >> RELU_SQUARED_OUTPUT_SHIFT)
        for value in TABLE_INPUTS
    ]
    sigmoid = [
        _round_positive_float_half_up(
            BYTE_MAXIMUM
            / (1.0 + math.exp(-value / float(1 << TABLE_INPUT_FRACTIONAL_BITS)))
        )
        for value in TABLE_INPUTS
    ]
    exponent = [
        _round_positive_float_half_up(
            BYTE_MAXIMUM
            * math.exp(min(value, 0) / float(1 << TABLE_INPUT_FRACTIONAL_BITS))
        )
        for value in TABLE_INPUTS
    ]
    return {
        "relu_squared_u8": relu_squared,
        "sigmoid_u8": sigmoid,
        "exp_u8": exponent,
    }


def table_lookup(table: list[int], signed_int8_input: int) -> int:
    """Look up a signed-int8 input in a 256-entry table."""
    if len(table) != 256 or any(type(value) is not int or not 0 <= value <= BYTE_MAXIMUM for value in table):
        raise ValueError("table must contain exactly 256 byte values")
    if type(signed_int8_input) is not int or not -128 <= signed_int8_input <= 127:
        raise ValueError("signed_int8_input must be in range -128..127")
    return table[signed_int8_input - SIGNED_INT8_MINIMUM]


def _rounding_test_values(shift_bits: int) -> list[int]:
    if shift_bits == 0:
        candidates = [-3, -2, -1, 0, 1, 2, 3]
    else:
        half = 1 << (shift_bits - 1)
        candidates = [
            -half - 1,
            -half,
            -half + 1,
            -1,
            0,
            1,
            half - 1,
            half,
            half + 1,
        ]
    return sorted(
        {
            value
            for value in candidates + [SIGNED_24_MINIMUM, SIGNED_24_MAXIMUM]
            if SIGNED_24_MINIMUM <= value <= SIGNED_24_MAXIMUM
        }
    )


def write_stage3_golden_data(repository_root: Path = REPOSITORY_ROOT) -> None:
    """Write deterministic shift vectors and activation-table values for later CEmu checks."""
    golden_directory = repository_root / "golden/stage3_tables"
    golden_directory.mkdir(parents=True, exist_ok=True)
    requantization_vectors = [
        {
            "value": value,
            "shift_bits": shift_bits,
            "expected": requantize_by_power_of_two(value, shift_bits),
        }
        for shift_bits in range(24)
        for value in _rounding_test_values(shift_bits)
    ]
    (golden_directory / "requantization_vectors.json").write_text(
        json.dumps(requantization_vectors, indent=2) + "\n", encoding="utf-8"
    )
    table_payload = {
        "input_minimum_signed_int8": SIGNED_INT8_MINIMUM,
        "input_fractional_bits_for_sigmoid_and_exp": TABLE_INPUT_FRACTIONAL_BITS,
        "relu_squared_output_divisor": 1 << RELU_SQUARED_OUTPUT_SHIFT,
        "rounding": "nearest, ties away from zero; tables generated on host",
        "tables": build_stage3_activation_tables(),
    }
    (golden_directory / "activation_tables.json").write_text(
        json.dumps(table_payload, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-golden", action="store_true")
    arguments = parser.parse_args()
    if not arguments.write_golden:
        parser.error("--write-golden is required")
    write_stage3_golden_data()


if __name__ == "__main__":
    main()

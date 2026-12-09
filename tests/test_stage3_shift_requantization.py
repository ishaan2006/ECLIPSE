import json
from pathlib import Path

import pytest

from reference.stage3_shift_requantization import (
    SIGNED_24_MAXIMUM,
    SIGNED_24_MINIMUM,
    build_stage3_activation_tables,
    divide_round_half_up_away_from_zero,
    requantize_by_power_of_two,
    table_lookup,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIRECTORY = REPOSITORY_ROOT / "golden/stage3_tables"


@pytest.mark.parametrize(
    ("value", "shift_bits", "expected"),
    [
        (7, 1, 4),
        (5, 1, 3),
        (-5, 1, -3),
        (-3, 1, -2),
        (3, 1, 2),
        (-1, 0, -1),
        (SIGNED_24_MINIMUM, 23, -1),
        (SIGNED_24_MAXIMUM, 23, 1),
    ],
)
def test_power_of_two_requantization_hand_cases(value, shift_bits, expected):
    assert requantize_by_power_of_two(value, shift_bits) == expected


def test_division_rounding_handles_negative_ties_away_from_zero():
    assert divide_round_half_up_away_from_zero(5, 2) == 3
    assert divide_round_half_up_away_from_zero(-5, 2) == -3
    assert divide_round_half_up_away_from_zero(4, 3) == 1
    assert divide_round_half_up_away_from_zero(-4, 3) == -1


@pytest.mark.parametrize(
    ("value", "shift_bits"),
    [(SIGNED_24_MINIMUM - 1, 0), (SIGNED_24_MAXIMUM + 1, 0), (0, -1), (0, 24)],
)
def test_requantization_rejects_out_of_range_inputs(value, shift_bits):
    with pytest.raises(ValueError):
        requantize_by_power_of_two(value, shift_bits)


def test_activation_tables_have_expected_hand_values_and_byte_range():
    tables = build_stage3_activation_tables()
    assert set(tables) == {"relu_squared_u8", "sigmoid_u8", "exp_u8"}
    assert all(len(table) == 256 for table in tables.values())
    assert all(0 <= value <= 255 for table in tables.values() for value in table)
    assert table_lookup(tables["relu_squared_u8"], -128) == 0
    assert table_lookup(tables["relu_squared_u8"], 16) == 4
    assert table_lookup(tables["sigmoid_u8"], 0) == 128
    assert table_lookup(tables["sigmoid_u8"], -128) == 0
    assert table_lookup(tables["sigmoid_u8"], 127) == 255
    assert table_lookup(tables["exp_u8"], 0) == 255
    assert table_lookup(tables["exp_u8"], -128) == 0
    assert table_lookup(tables["exp_u8"], 127) == 255


def test_golden_vectors_and_activation_tables_match_reference():
    vectors = json.loads((GOLDEN_DIRECTORY / "requantization_vectors.json").read_text())
    assert len(vectors) >= 250
    for vector in vectors:
        assert requantize_by_power_of_two(vector["value"], vector["shift_bits"]) == vector["expected"]

    table_payload = json.loads((GOLDEN_DIRECTORY / "activation_tables.json").read_text())
    assert table_payload["tables"] == build_stage3_activation_tables()

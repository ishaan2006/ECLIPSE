"""Independent, hand-counted R97 fixtures; no protected evaluation rows."""

from __future__ import annotations

from copy import deepcopy

import pytest

from tests.test_ffn_research_decode_modes import (
    DECODE_MODES,
    MODE_NO_INJECTION,
    MODE_SHIPPED_INJECTION,
    MODE_STRIP929,
    _decode,
)
from tools.ffn_observatory.research.decode_mode_matrix import build_decode_mode_matrix


def test_hand_built_mode_matrix_counts_unknown_zero_and_transitions_separately():
    # Two scored rows plus one row absent from every mode. The third row proves
    # missing data contributes to unknown, not to incorrect/zero correctness.
    records = [_decode(mode) for mode in DECODE_MODES]
    records.extend(
        [
            dict(_decode(MODE_SHIPPED_INJECTION), row_id="second", expression_correct=False),
            dict(_decode(MODE_STRIP929), row_id="second", expression_correct=True),
        ]
    )
    expected = ["row-6x7", "second", "missing"]
    result = build_decode_mode_matrix(records, expected_row_ids=expected)

    assert result["expected_row_count"] == 3
    assert result["per_mode"] == {
        MODE_NO_INJECTION: {"correct": 1, "incorrect": 0, "unknown": 2},
        MODE_SHIPPED_INJECTION: {"correct": 1, "incorrect": 1, "unknown": 1},
        MODE_STRIP929: {"correct": 2, "incorrect": 0, "unknown": 1},
    }
    assert result["outcome_combinations"] == {
        "correct|correct|correct": 1,
        "unknown|incorrect|correct": 1,
        "unknown|unknown|unknown": 1,
    }
    assert result["pairwise_transitions"][f"{MODE_NO_INJECTION}->{MODE_SHIPPED_INJECTION}"] == {
        "correct_to_correct": 1,
        "correct_to_incorrect": 0,
        "incorrect_to_correct": 0,
        "incorrect_to_incorrect": 0,
        "unknown_involved": 2,
    }
    assert result["origin_outcomes"]["runtime_injected"][MODE_SHIPPED_INJECTION] == {
        "correct": 0,
        "incorrect": 0,
        "unknown": 3,
    }


def test_origin_verdicts_are_counted_in_separate_buckets_and_null_stays_unknown():
    model_record = dict(_decode(MODE_NO_INJECTION), origin_outcomes={"model_generated": True})
    runtime_record = dict(_decode(MODE_SHIPPED_INJECTION), origin_outcomes={"runtime_injected": False})
    result = build_decode_mode_matrix(
        [model_record, runtime_record], expected_row_ids=["row-6x7"], modes=DECODE_MODES[:2]
    )
    assert result["origin_outcomes"]["model_generated"][MODE_NO_INJECTION] == {
        "correct": 1,
        "incorrect": 0,
        "unknown": 0,
    }
    assert result["origin_outcomes"]["runtime_injected"][MODE_SHIPPED_INJECTION] == {
        "correct": 0,
        "incorrect": 1,
        "unknown": 0,
    }
    assert result["origin_outcomes"]["model_generated"][MODE_SHIPPED_INJECTION]["unknown"] == 1


def test_invalid_outcomes_and_unexpected_rows_are_rejected():
    malformed = deepcopy(_decode(MODE_NO_INJECTION))
    malformed["origin_outcomes"] = {"runtime_injected": 0}
    with pytest.raises(ValueError, match="true, false, or null"):
        build_decode_mode_matrix([malformed], expected_row_ids=["row-6x7"], modes=[MODE_NO_INJECTION])

    with pytest.raises(ValueError, match="outside expected_row_ids"):
        build_decode_mode_matrix([_decode(MODE_STRIP929)], expected_row_ids=["elsewhere"])

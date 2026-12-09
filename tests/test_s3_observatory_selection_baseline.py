"""O1 baseline: selection-row records and reproduction check. Acceptance test (written before the tool).

The baseline runs the current student on the 133 selection rows only. Two decode paths are measured and labelled:
- raw_no_injection: the path E038 used to report 76/133 (generate_bot_reply_raw_without_calc_injection).
- shipped_runtime_injection: the runtime path with <calc> result injection (generate_bot_reply_with_calc_runtime).
A run refuses to proceed unless its hypothesis is committed and matches its stamp (R48). A count other than the
expected reproduction count is reported as a failed reproduction, and records are not marked as valid baselines.
These tests use fakes; no model, no tokenizer model file, and no eval rows are loaded.
"""

from __future__ import annotations

import json

import pytest

from tools.ffn_observatory.research.selection_baseline import (
    EXPECTED_REPRODUCTION_COUNT,
    EXPECTED_SELECTION_ROWS,
    answer_correct_from_reply_ids,
    build_record,
    check_reproduction,
    verify_stamp_matches_hypothesis,
)


class FakeProcessor:
    """Decodes ids to text with a fixed vocabulary, like the sentencepiece processor for these tests."""

    def __init__(self, pieces: dict[int, str]) -> None:
        self.pieces = pieces

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)


PIECES = {1: "<calc>", 2: "</calc>", 3: "1", 4: "2", 5: " + ", 6: "3", 7: "4", 8: "9"}


def test_correct_first_calc_is_scored_against_gold_result() -> None:
    processor = FakeProcessor(PIECES)
    reply = [1, 3, 5, 4, 2, 7]  # <calc>1 + 2</calc>4 -> first expression evaluates to 3, gold says 3
    assert answer_correct_from_reply_ids(processor, reply, gold_result="3") is True
    assert answer_correct_from_reply_ids(processor, reply, gold_result="4") is False


def test_missing_calc_span_or_missing_gold_is_not_correct() -> None:
    processor = FakeProcessor(PIECES)
    assert answer_correct_from_reply_ids(processor, [3, 5, 4], gold_result="3") is False
    assert answer_correct_from_reply_ids(processor, [1, 3, 5, 4, 2], gold_result=None) is False


def test_record_maps_to_browser_fields_with_verdicts_and_no_invented_expression_correctness() -> None:
    row = build_record(index=7, mode="raw_no_injection", metric_row={
        "category": "arithmetic", "style": "ste", "user_prompt": "what is 1 + 2",
        "model_reply": "<calc>1 + 2</calc>3", "answer_correct": True, "syntax_valid": True,
        "gold_bot_reply": "<calc>1 + 2</calc>3", "gold_result": "3", "evaluated_result": "3",
        "expression": "1 + 2", "ended": True,
    }, checkpoint_sha256="c" * 64)
    assert row["row_id"] == "sel007"
    assert row["prompt"] == "what is 1 + 2"
    assert row["gold"] == "<calc>1 + 2</calc>3"
    assert row["output"] == "<calc>1 + 2</calc>3"
    assert row["verdict"] == {"expression_correct": None, "numerical_correct": True, "syntax_valid": True}
    assert row["split"] == "selection" and row["decode_mode"] == "raw_no_injection"


def test_reproduction_check_reports_match_and_mismatch_without_hiding_either() -> None:
    assert check_reproduction(76) == {"status": "reproduced", "observed": 76, "expected": 76}
    mismatch = check_reproduction(75)
    assert mismatch["status"] == "not_reproduced"
    assert mismatch["observed"] == 75
    assert EXPECTED_REPRODUCTION_COUNT == 76 and EXPECTED_SELECTION_ROWS == 133


def test_wrong_selection_size_is_refused() -> None:
    from tools.ffn_observatory.research.selection_baseline import require_selection_size

    require_selection_size(133)
    with pytest.raises(AssertionError, match="133"):
        require_selection_size(132)


def test_run_refuses_without_a_committed_matching_stamp(tmp_path) -> None:
    stamp = tmp_path / "stamp.json"
    stamp.write_text(json.dumps({"status": "committed-matching", "commit": "a" * 40,
                                 "hypothesis_blob_sha": "b" * 40, "relative_path": "h.md"}))
    with pytest.raises(PermissionError, match="not committed|does not match"):
        verify_stamp_matches_hypothesis(stamp, current_status="uncommitted", current_commit="a" * 40,
                                        current_blob="b" * 40)
    with pytest.raises(PermissionError, match="does not match"):
        verify_stamp_matches_hypothesis(stamp, current_status="committed-matching", current_commit="c" * 40,
                                        current_blob="b" * 40)
    verify_stamp_matches_hypothesis(stamp, current_status="committed-matching", current_commit="a" * 40,
                                    current_blob="b" * 40)

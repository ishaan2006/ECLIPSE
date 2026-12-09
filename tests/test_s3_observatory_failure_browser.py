"""O1 / R01 failure browser: acceptance test (written before the implementation).

Spec R01 gate: known deletion, insertion and swapped-operator fixtures highlight the exact spans; missing gold is
"unscored"; browsing cached results creates no new evaluation execution. Expression correctness, numerical
correctness and syntax validity are reported separately. Final-eval rows are read only as authorized cached results.
"""

from __future__ import annotations

import json
from unittest import mock

import pytest

from reference import stage3_calc_evaluator as evaluator
from tools.ffn_observatory.research.failure_browser import (
    BrowserPolicyError,
    browse_page,
    character_diff,
    load_saved_rows,
    token_diff,
)


def test_deletion_highlights_the_exact_deleted_span() -> None:
    spans = character_diff(gold="123 + 456", produced="123 + 56")
    deletions = [s for s in spans if s.kind == "delete"]
    # "123 + 456": the deleted "4" is at index 6 (indices 0-5 are "123 + ")
    assert [(s.gold_start, s.gold_end, s.gold_text) for s in deletions] == [(6, 7, "4")]


def test_insertion_highlights_the_exact_inserted_span() -> None:
    spans = character_diff(gold="12 * 3", produced="12 * 33")
    insertions = [s for s in spans if s.kind == "insert"]
    assert [(s.produced_start, s.produced_end, s.produced_text) for s in insertions] == [(6, 7, "3")]


def test_swapped_operator_highlights_the_operator_only() -> None:
    spans = character_diff(gold="12 / 4", produced="12 * 4")
    changed = [s for s in spans if s.kind != "equal"]
    assert len(changed) == 1
    assert (changed[0].kind, changed[0].gold_text, changed[0].produced_text) == ("replace", "/", "*")
    assert (changed[0].gold_start, changed[0].gold_end) == (3, 4)


def test_multi_character_digit_error_is_a_character_span_not_a_token_span() -> None:
    # tok_v1 piece "351" versus "35": the dropped digit is visible at character level
    spans = character_diff(gold="351", produced="35")
    assert [(s.kind, s.gold_text) for s in spans if s.kind != "equal"] == [("delete", "1")]


def test_token_diff_reports_piece_level_changes() -> None:
    pieces = {1: "351", 2: "35", 3: "+", 4: "7"}
    changes = token_diff(gold_ids=[1, 3, 4], produced_ids=[2, 3, 4], piece_text=pieces)
    assert [(c.kind, c.gold_text, c.produced_text) for c in changes if c.kind != "equal"] == [
        ("replace", "351", "35")
    ]


def _row(row_id, **overrides):
    base = {
        "row_id": row_id,
        "prompt": "what is 12 divided by 4",
        "gold": "12 / 4",
        "output": "12 / 4",
        "split": "selection",
        "checkpoint": "student_cand_a",
        "decode_mode": "shipped",
        "verdict": {"expression_correct": True, "numerical_correct": True, "syntax_valid": True},
    }
    base.update(overrides)
    return base


def test_missing_gold_is_unscored_not_failed_or_correct() -> None:
    page = browse_page([_row("r1", gold=None, verdict=None)], page=1, page_size=10)
    row = page["rows"][0]
    assert row["status"] == "unscored"
    assert row["verdict"]["expression_correct"] is None
    assert row["verdict"]["numerical_correct"] is None


def test_separate_verdict_fields_are_shown_as_stored() -> None:
    rows = [_row("r2", output="12 * 4", verdict={"expression_correct": False, "numerical_correct": False,
                                                  "syntax_valid": True})]
    page = browse_page(rows, page=1, page_size=10)
    shown = page["rows"][0]
    assert shown["verdict"] == {"expression_correct": False, "numerical_correct": False, "syntax_valid": True}
    assert shown["diff"]["character"] and any(s["kind"] == "replace" for s in shown["diff"]["character"])


def test_browsing_cached_results_executes_no_evaluation() -> None:
    rows = [_row(f"r{index}", output="12 * 4") for index in range(25)]
    with mock.patch.object(evaluator, "evaluate_expression", side_effect=AssertionError("evaluator was called")), \
            mock.patch.object(evaluator, "evaluate_expression_or_error", side_effect=AssertionError("called")):
        page = browse_page(rows, page=2, page_size=10)
    assert len(page["rows"]) == 10
    assert page["total_rows"] == 25 and page["page"] == 2


def test_pagination_is_stable_by_row_id() -> None:
    rows = [_row(f"r{index:03d}") for index in range(12)]
    first = browse_page(list(reversed(rows)), page=1, page_size=5)
    assert [r["row_id"] for r in first["rows"]] == ["r000", "r001", "r002", "r003", "r004"]


def test_final_eval_rows_are_refused_unless_authorized_cached(tmp_path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(_row("f1", split="final_eval")) + "\n", encoding="utf-8")
    with pytest.raises(BrowserPolicyError, match="final_eval"):
        load_saved_rows(path)
    assert load_saved_rows(path, authorized_cached_final_eval=True)[0]["row_id"] == "f1"


def test_saved_rows_file_round_trips_without_changes(tmp_path) -> None:
    path = tmp_path / "rows.jsonl"
    original = [_row("a"), _row("b", output="12 * 4")]
    path.write_text("\n".join(json.dumps(r) for r in original) + "\n", encoding="utf-8")
    loaded = load_saved_rows(path)
    assert loaded == original

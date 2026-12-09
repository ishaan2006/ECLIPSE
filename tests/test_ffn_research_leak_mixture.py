"""Synthetic-only acceptance tests for R09/R34."""
import json

import pytest

from tools.ffn_observatory.research.data_mixture import explore_mixture
from tools.ffn_observatory.research.split_leak_checker import check_splits, opaque_split_fixture


def _row(text, expression, answer=None):
    return {"turns": [{"role": "user", "text": text}, {"role": "bot", "text": answer or f"<calc>{expression}</calc>"}]}


def test_r09_detects_each_overlap_family_and_normalizes_commutative_operands(tmp_path):
    training = [_row("Add 3 and 5 apples", "3 + 5", "same exact answer")]
    selection = [_row("Add 3 and 5 apples", "3+5", "same exact answer"),
                 _row("Add 5 and 3 apples", "5 + 3", "different")]
    protected = opaque_split_fixture([_row("Add 3 and 5 apples", "3+5", "same exact answer")], split="final_eval")
    registry = {"final_eval": {"status": "frozen", "sha256": protected["sha256"]}}
    result = check_splits({"training": training, "selection": selection, "final_eval": protected},
                          registry=registry, log_path=tmp_path / "access.jsonl")
    kinds = {x["kind"] for x in result.findings if x["right"] == "selection"}
    assert kinds == {"exact_text", "normalized_expression", "near_duplicate_family"}
    assert any(x["right"] == "final_eval" and x["kind"] == "exact_text" for x in result.findings)
    assert "Add 3" not in json.dumps(result.__dict__)


def test_r09_clean_control_manifest_and_empty_split(tmp_path):
    protected = opaque_split_fixture([], split="final_eval")
    result = check_splits({"training": [_row("one", "1")], "selection": [], "final_eval": protected},
                          registry={"final_eval": {"status": "frozen", "sha256": protected["sha256"]}},
                          log_path=tmp_path / "access.jsonl", manifests={"ckpt": {"training_splits": ["training"]}})
    assert result.findings == ()
    assert result.splits["selection"]["coverage_rows"] == 0
    assert result.empty_splits == ("selection", "final_eval")


def test_r09_refuses_unregistered_or_tampered_protected_fixture_without_echoing_text(tmp_path):
    protected = opaque_split_fixture([_row("SECRET PROTECTED ROW", "1+2")], split="final_eval")
    with pytest.raises(ValueError, match="not registered"):
        check_splits({"training": [], "final_eval": protected}, registry={}, log_path=tmp_path / "log")
    assert "SECRET PROTECTED ROW" not in json.dumps(protected)


def test_r34_exact_counts_weights_unknowns_and_realized_are_distinct():
    rows = [{"category": "arith", "text": "Add 10 and 2", "expression": "10 + 2"},
            {"category": "story", "text": "Multiply 4 by 3", "expression": "4*3"},
            {"text": "unknown category", "expression": "0"}]
    result = explore_mixture(rows, weights={"arith": 2.0, "story": 0.5},
                             realized_batch_rows=[{"category": "story"}, {}])
    assert result["categories"] == {"arith": 1, "story": 1}
    assert result["unknown_category_rows"] == 1
    assert result["operators"] == {"*": 1, "+": 1, "unknown": 1}
    assert result["digit_length_pairs"] == {"2/1": 1, "1/1": 1, "1": 1}
    assert result["weighted_mass"] == 2.5
    assert result["realized_sampled_batch_counts"] == {"story": 1, "unknown": 1}


def test_r34_missing_weights_are_null_but_real_zero_weight_is_preserved():
    rows = [{"category": "zero", "text": "none", "expression": "0"}]
    assert explore_mixture(rows)["weighted_mass"] is None
    assert explore_mixture(rows, weights={"zero": 0})["weighted_mass"] == 0


def test_r34_rejects_negative_weights():
    with pytest.raises(ValueError, match="non-negative"):
        explore_mixture([], weights={"bad": -1})

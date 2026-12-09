from __future__ import annotations

import pytest

from tools.ffn_observatory.research.calibration import MarginRow, evaluate_margins, fit_grouped_threshold
from tools.ffn_observatory.research.retry_simulator import RetryRow, simulate_retries


def test_error_auroc_matches_brute_force_pair_counting_and_bins_are_not_probabilities() -> None:
    rows = [
        MarginRow("e1", "g1", 0.1, True),
        MarginRow("e2", "g2", 0.4, True),
        MarginRow("c1", "g3", 0.2, False),
        MarginRow("c2", "g4", 0.8, False),
        MarginRow("c3", "g5", 0.4, False),
    ]
    # Correct/error pair contributions: e1 beats all 3, e2 beats 1 and ties 1 => 4.5 / 6.
    result = evaluate_margins(rows, reliability_bin_count=2)
    assert result["auroc"] == pytest.approx(3 / 4)
    # AP groups equal scores: the .4 error ties one correct row, after the .2 correct row.
    assert result["average_precision"] == pytest.approx(3 / 4)
    assert result["rows_scored"] == 5
    assert sum(item["count"] for item in result["reliability_bins"] if item is not None) == 5
    assert result["reliability_bins"][0]["error_rate"] == pytest.approx(1 / 2)


def test_single_class_and_missing_margin_are_undefined_or_unscored_not_zero() -> None:
    single_class = evaluate_margins([MarginRow("c", "g", 0.0, False)])
    assert single_class["auroc"] is None
    assert single_class["average_precision"] is None
    missing = evaluate_margins([MarginRow("u", "g", None, True)])
    assert missing["rows_scored"] == 0
    assert missing["rows_missing_margin"] == 1
    assert missing["auroc"] is None


def test_threshold_uses_disjoint_groups_and_rejects_overlap() -> None:
    fit = [MarginRow("f1", "fit-a", 0.1, True), MarginRow("f2", "fit-b", 0.8, False)]
    evaluation = [MarginRow("e1", "eval-a", 0.2, True), MarginRow("e2", "eval-b", 0.9, False)]
    threshold, report = fit_grouped_threshold(fit, evaluation)
    assert threshold.fit_group_ids == {"fit-a", "fit-b"}
    assert set(report["fit_group_ids"]).isdisjoint(report["evaluation_group_ids"])
    with pytest.raises(ValueError, match="groups overlap"):
        fit_grouped_threshold(fit, [MarginRow("e1", "fit-a", 0.2, True)])


def test_protected_role_is_refused_and_fit_requires_both_classes() -> None:
    with pytest.raises(ValueError, match="protected data is refused"):
        evaluate_margins([MarginRow("p", "g", 0.0, True, role="final_eval")])
    with pytest.raises(ValueError, match="both correct and error"):
        fit_grouped_threshold([MarginRow("f", "fit", 0.0, True)], [MarginRow("e", "eval", 0.2, False)])


def _threshold() -> object:
    return fit_grouped_threshold(
        [MarginRow("f1", "fit-a", 0.1, True), MarginRow("f2", "fit-b", 0.8, False)],
        [MarginRow("e1", "cal-a", 0.2, True), MarginRow("e2", "cal-b", 0.9, False)],
    )[0]


def test_never_retry_preserves_baseline_exactly_and_always_matches_constrained() -> None:
    rows = [
        RetryRow("r1", "eval-a", 0.1, (7, 8), False, (7, 9), True, fallback_count=1,
                 baseline_runtime_ms=2.0, constrained_runtime_ms=3.0),
        RetryRow("r2", "eval-b", None, (4,), True, (5,), False, fallback_count=2,
                 baseline_runtime_ms=1.0, constrained_runtime_ms=1.5),
    ]
    never = simulate_retries(rows, threshold=_threshold(), control="never")
    assert [row["output"] for row in never["rows"]] == [list(row.baseline_output) for row in rows]
    assert [row["correct"] for row in never["rows"]] == [row.baseline_correct for row in rows]
    assert never["triggered_rows"] == 0
    always = simulate_retries(rows, threshold=_threshold(), control="always")
    assert [row["output"] for row in always["rows"]] == [list(row.constrained_output) for row in rows]
    assert always["triggered_rows"] == 2
    assert always["corrected_pairs"] == 1
    assert always["broken_pairs"] == 1


def test_null_margin_does_not_trigger_and_fit_groups_cannot_enter_retry_evaluation() -> None:
    row = RetryRow("r", "eval", None, (1,), False, (2,), True)
    result = simulate_retries([row], threshold=_threshold())
    assert result["trigger_rate"] == 0.0
    with pytest.raises(ValueError, match="overlap"):
        simulate_retries([RetryRow("r", "fit-a", 0.0, (1,), False, (2,), True)], threshold=_threshold())

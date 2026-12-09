"""Acceptance tests for the E039 no-regression drift guard."""

from __future__ import annotations

import pytest

from tools.ffn_observatory.research.monitor_drift import (
    DRIFT_LIMITS,
    build_drift_result,
    metric_check,
)


def test_metric_boundaries_and_failure_directions() -> None:
    assert metric_check("45_token_loss", 3.858)["status"] == "pass"
    assert metric_check("story_loss", 4.239)["status"] == "pass"
    assert metric_check("syntax_rate", 0.98)["status"] == "pass"
    assert metric_check("45_token_loss", 3.8581)["status"] == "fail"
    assert metric_check("story_loss", 4.2391)["status"] == "fail"
    assert metric_check("syntax_rate", 0.9799)["status"] == "fail"


def test_missing_and_non_finite_values_never_pass() -> None:
    assert metric_check("45_token_loss", None)["status"] == "pending"
    assert metric_check("syntax_rate", float("nan"))["status"] == "fail"
    assert metric_check("story_loss", float("inf"))["status"] == "fail"


def test_result_reports_each_configuration_and_only_passes_when_both_pass() -> None:
    incumbent = {"45_token_loss": 3.8, "story_loss": 4.1, "syntax_rate": 0.987}
    candidate = dict(incumbent)
    result = build_drift_result(candidate=candidate, incumbent=incumbent)
    assert result["status"] == "pass"
    assert result["candidate"]["metrics"]["syntax_rate"]["status"] == "pass"
    assert result["incumbent"]["metrics"]["story_loss"]["status"] == "pass"
    assert result["limits"] == DRIFT_LIMITS

    result = build_drift_result(candidate={**candidate, "syntax_rate": 0.97}, incumbent=incumbent)
    assert result["status"] == "fail"

    result = build_drift_result(candidate={**candidate, "syntax_rate": None}, incumbent=incumbent)
    assert result["status"] == "pending"


def test_unknown_metric_name_is_rejected() -> None:
    with pytest.raises(KeyError):
        metric_check("unknown", 1.0)

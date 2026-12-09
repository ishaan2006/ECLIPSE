"""Metric-level no-regression checks for the E039 shipped configuration [host]."""

from __future__ import annotations

import math
from collections.abc import Mapping

DRIFT_LIMITS = {
    "45_token_loss": {"comparison": "<=", "threshold": 3.858},
    "story_loss": {"comparison": "<=", "threshold": 4.239},
    "syntax_rate": {"comparison": ">=", "threshold": 0.98},
}


def metric_check(name: str, value: float | None) -> dict:
    """Score one required metric. Missing is pending; malformed/non-finite is failure."""
    if name not in DRIFT_LIMITS:
        raise KeyError(f"unknown drift metric: {name}")
    rule = DRIFT_LIMITS[name]
    comparison = rule["comparison"]
    threshold = rule["threshold"]
    if value is None:
        status = "pending"
    elif not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        status = "fail"
    elif comparison == "<=":
        status = "pass" if float(value) <= threshold else "fail"
    else:
        status = "pass" if float(value) >= threshold else "fail"
    return {
        "value": value,
        "comparison": comparison,
        "threshold": threshold,
        "status": status,
        "label": "[host]" if value is not None else None,
    }


def _configuration(metrics: Mapping[str, float | None]) -> dict:
    checks = {name: metric_check(name, metrics.get(name)) for name in DRIFT_LIMITS}
    statuses = {entry["status"] for entry in checks.values()}
    status = "fail" if "fail" in statuses else "pending" if "pending" in statuses else "pass"
    return {"metrics": checks, "status": status, "label": "[host]"}


def build_drift_result(*, candidate: Mapping[str, float | None], incumbent: Mapping[str, float | None]) -> dict:
    """Build a reproducible structured result for both shipped configurations."""
    candidate_result = _configuration(candidate)
    incumbent_result = _configuration(incumbent)
    statuses = {candidate_result["status"], incumbent_result["status"]}
    overall = "fail" if "fail" in statuses else "pending" if "pending" in statuses else "pass"
    return {
        "monitor": "E039 drift guard",
        "status": overall,
        "limits": DRIFT_LIMITS,
        "candidate": candidate_result,
        "incumbent": incumbent_result,
        "label": "[host]",
    }

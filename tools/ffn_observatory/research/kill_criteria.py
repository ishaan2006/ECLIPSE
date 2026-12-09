"""R100 safe evaluator for versioned numeric kill criteria [host].

Criterion v1 is a closed, typed comparison object. It is data, never Python code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

CRITERION_VERSION = 1
COMPARISON_OPERATORS = frozenset({"<", "<=", "==", ">=", ">"})
CRITERION_KINDS = frozenset({"kill", "accept", "stop"})


def validate_criterion(criterion: object) -> dict:
    """Validate and return a normalized criterion; reject extra keys and code-shaped values."""
    if not isinstance(criterion, Mapping):
        raise TypeError("criterion must be an object")
    if set(criterion) != {"version", "kind", "predicate"}:
        raise ValueError("criterion keys must be exactly version, kind, predicate")
    if type(criterion["version"]) is not int or criterion["version"] != CRITERION_VERSION:
        raise ValueError(f"criterion version must be {CRITERION_VERSION}")
    kind = criterion["kind"]
    if kind not in CRITERION_KINDS:
        raise ValueError(f"criterion kind must be one of {sorted(CRITERION_KINDS)}")
    predicate = criterion["predicate"]
    if not isinstance(predicate, Mapping) or set(predicate) != {"metric", "op", "threshold", "unit"}:
        raise ValueError("predicate keys must be exactly metric, op, threshold, unit")
    metric, operator, threshold, unit = (predicate[key] for key in ("metric", "op", "threshold", "unit"))
    if not isinstance(metric, str) or not metric.strip():
        raise ValueError("predicate metric must be a non-empty string")
    if operator not in COMPARISON_OPERATORS:
        raise ValueError(f"predicate op must be one of {sorted(COMPARISON_OPERATORS)}")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("predicate threshold must be numeric")
    if not math.isfinite(threshold):
        raise ValueError("predicate threshold must be finite")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("predicate unit must be a non-empty string")
    return {
        "version": CRITERION_VERSION,
        "kind": kind,
        "predicate": {"metric": metric, "op": operator, "threshold": threshold, "unit": unit},
    }


def evaluate_criterion(criterion: object, metrics: Mapping[str, object]) -> dict:
    """Return pass/fail/unknown and the criterion's action; missing/nonfinite values stay unknown.

    Metrics use ``{"value": number, "unit": string}``. Unit mismatch is a schema error, not unknown.
    """
    validated = validate_criterion(criterion)
    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be an object keyed by metric name")
    predicate = validated["predicate"]
    metric_name = predicate["metric"]
    if metric_name not in metrics:
        return _result(validated, "unknown", None, "metric_missing")
    measurement = metrics[metric_name]
    if not isinstance(measurement, Mapping) or set(measurement) != {"value", "unit"}:
        raise ValueError(f"metric {metric_name!r} must contain exactly value and unit")
    if measurement["unit"] != predicate["unit"]:
        raise ValueError(
            f"metric {metric_name!r} unit {measurement['unit']!r} does not match criterion unit {predicate['unit']!r}"
        )
    value = measurement["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"metric {metric_name!r} value must be numeric")
    if not math.isfinite(value):
        return _result(validated, "unknown", None, "metric_nonfinite")
    threshold = predicate["threshold"]
    operator = predicate["op"]
    passed = {
        "<": value < threshold,
        "<=": value <= threshold,
        "==": value == threshold,
        ">=": value >= threshold,
        ">": value > threshold,
    }[operator]
    return _result(validated, "pass" if passed else "fail", value, None)


def _result(criterion: dict, status: str, observed: object, reason: str | None) -> dict:
    action = criterion["kind"] if status == "pass" else ("unknown" if status == "unknown" else "continue")
    return {
        "criterion_version": criterion["version"],
        "kind": criterion["kind"],
        "metric": criterion["predicate"]["metric"],
        "status": status,
        "action": action,
        "observed": observed,
        "threshold": criterion["predicate"]["threshold"],
        "unit": criterion["predicate"]["unit"],
        "reason": reason,
    }

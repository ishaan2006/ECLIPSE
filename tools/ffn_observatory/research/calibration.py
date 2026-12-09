"""Held-out development margin calibration and error detection (R24). [host]

Margins remain raw logits differences; reliability bins describe observed error rate by margin band and do not
reinterpret logits as probabilities. Rows are passed in by the caller and are limited to development/selection roles.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

ALLOWED_ROLES = frozenset({"development", "selection"})


@dataclass(frozen=True)
class MarginRow:
    row_id: str
    group_id: str
    margin: float | None
    is_error: bool
    role: str = "development"


@dataclass(frozen=True)
class MarginThreshold:
    threshold: float
    comparator: str
    fit_group_ids: frozenset[str]
    objective: str


def _validate_rows(rows: Sequence[MarginRow]) -> list[MarginRow]:
    if not rows:
        raise ValueError("at least one margin row is required")
    seen: set[str] = set()
    valid: list[MarginRow] = []
    for row in rows:
        if not isinstance(row, MarginRow):
            raise TypeError("rows must contain MarginRow values")
        if not row.row_id or row.row_id in seen:
            raise ValueError(f"row_id must be non-empty and unique: {row.row_id!r}")
        seen.add(row.row_id)
        if not row.group_id:
            raise ValueError(f"group_id must be non-empty for row {row.row_id!r}")
        if row.role not in ALLOWED_ROLES:
            raise ValueError(f"role {row.role!r} is not allowed for calibration; protected data is refused")
        if not isinstance(row.is_error, bool):
            raise TypeError(f"is_error must be bool for row {row.row_id!r}")
        if row.margin is not None:
            if not isinstance(row.margin, (int, float)) or not math.isfinite(float(row.margin)):
                raise ValueError(f"margin must be finite or None for row {row.row_id!r}")
            valid.append(row)
    return valid


def _roc_pr(rows: Sequence[MarginRow]) -> dict[str, float | None]:
    positives = sum(row.is_error for row in rows)
    negatives = len(rows) - positives
    if positives == 0 or negatives == 0:
        return {"auroc": None, "average_precision": None}
    # Error detector score is -margin. Count every positive/negative pair independently, with half credit for ties.
    wins_twice = sum(
        2 if error.margin < correct.margin else 1 if error.margin == correct.margin else 0
        for error in rows if error.is_error
        for correct in rows if not correct.is_error
    )
    auroc = wins_twice / (2 * positives * negatives)
    ordered = sorted(rows, key=lambda row: float(row.margin))  # ascending margin => high error score
    seen_positive = 0
    seen_total = 0
    precision_sum = 0.0
    index = 0
    while index < len(ordered):
        score = float(ordered[index].margin)
        end = index
        while end < len(ordered) and float(ordered[end].margin) == score:
            end += 1
        group_positive = sum(row.is_error for row in ordered[index:end])
        seen_positive += group_positive
        seen_total += end - index
        precision_sum += group_positive * (seen_positive / seen_total)
        index = end
    return {"auroc": auroc, "average_precision": precision_sum / positives}


def _coverage_error(rows: Sequence[MarginRow]) -> list[dict[str, float | int]]:
    ordered = sorted(rows, key=lambda row: float(row.margin), reverse=True)
    errors = 0
    result: list[dict[str, float | int]] = []
    for count, row in enumerate(ordered, start=1):
        errors += int(row.is_error)
        result.append({"covered": count, "coverage": count / len(ordered), "errors": errors,
                       "error_rate": errors / count})
    return result


def evaluate_margins(rows: Sequence[MarginRow], *, reliability_bin_count: int = 10) -> dict[str, Any]:
    """Summarize error detection, reliability-by-margin bins, and confidence coverage curve."""
    if reliability_bin_count <= 0:
        raise ValueError("reliability_bin_count must be positive")
    scored = _validate_rows(rows)
    if not scored:
        return {"label": "[host]", "rows_total": len(rows), "rows_scored": 0, "rows_missing_margin": len(rows),
                "auroc": None, "average_precision": None, "reliability_bins": [], "coverage_error": []}
    low, high = min(float(row.margin) for row in scored), max(float(row.margin) for row in scored)
    bins: list[dict[str, float | int] | None] = []
    for index in range(reliability_bin_count):
        if high == low:
            members = scored if index == 0 else []
        else:
            left = low + (high - low) * index / reliability_bin_count
            right = low + (high - low) * (index + 1) / reliability_bin_count
            members = [row for row in scored if left <= float(row.margin) < right or
                       (index == reliability_bin_count - 1 and float(row.margin) == high)]
        bins.append({"count": len(members), "mean_margin": sum(float(row.margin) for row in members) / len(members),
                     "error_rate": sum(row.is_error for row in members) / len(members)} if members else None)
    metrics = _roc_pr(scored)
    return {"label": "[host]", "rows_total": len(rows), "rows_scored": len(scored),
            "rows_missing_margin": len(rows) - len(scored), **metrics, "reliability_bins": bins,
            "coverage_error": _coverage_error(scored)}


def fit_grouped_threshold(fit_rows: Sequence[MarginRow], evaluation_rows: Sequence[MarginRow]) -> tuple[MarginThreshold, dict[str, Any]]:
    """Fit an error-trigger threshold by balanced accuracy on groups disjoint from held-out evaluation groups."""
    fit = _validate_rows(fit_rows)
    evaluation = _validate_rows(evaluation_rows)
    fit_groups = frozenset(row.group_id for row in fit_rows)
    evaluation_groups = frozenset(row.group_id for row in evaluation_rows)
    overlap = fit_groups & evaluation_groups
    if overlap:
        raise ValueError(f"fit and evaluation groups overlap: {sorted(overlap)!r}")
    if not fit or not evaluation:
        raise ValueError("threshold fitting and held-out evaluation both need scored rows")
    if len({row.is_error for row in fit}) < 2:
        raise ValueError("threshold fitting requires both correct and error labels")
    margins = sorted({float(row.margin) for row in fit})
    candidates = [math.nextafter(margins[0], -math.inf), *margins,
                  math.nextafter(margins[-1], math.inf)]
    # Trigger on margin <= threshold; maximize balanced accuracy, then select the most conservative (lowest) threshold.
    def balanced_accuracy(threshold: float) -> float:
        tp = sum(row.is_error and float(row.margin) <= threshold for row in fit)
        fn = sum(row.is_error and float(row.margin) > threshold for row in fit)
        fp = sum(not row.is_error and float(row.margin) <= threshold for row in fit)
        tn = sum(not row.is_error and float(row.margin) > threshold for row in fit)
        return 0.5 * (tp / (tp + fn) + tn / (tn + fp))

    threshold = min(candidates, key=lambda value: (-balanced_accuracy(value), value))
    frozen = MarginThreshold(threshold, "margin <= threshold", fit_groups, "balanced_accuracy")
    metrics = evaluate_margins(evaluation)
    metrics["threshold"] = threshold
    metrics["threshold_comparator"] = frozen.comparator
    metrics["fit_group_ids"] = sorted(fit_groups)
    metrics["evaluation_group_ids"] = sorted(evaluation_groups)
    metrics["fit_balanced_accuracy"] = balanced_accuracy(threshold)
    return frozen, metrics

"""Margin-triggered constrained retry simulation (R31). [host]

This is a deterministic row-level simulator. It consumes outcomes from two decoders supplied by the caller; it does not
run a model, tune thresholds, read datasets, or infer a threshold from evaluation outcomes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from tools.ffn_observatory.research.calibration import MarginThreshold

RetryControl = Literal["threshold", "never", "always"]


@dataclass(frozen=True)
class RetryRow:
    row_id: str
    group_id: str
    margin: float | None
    baseline_output: tuple[int, ...]
    baseline_correct: bool
    constrained_output: tuple[int, ...]
    constrained_correct: bool
    fallback_count: int = 0
    baseline_runtime_ms: float = 0.0
    constrained_runtime_ms: float = 0.0


def simulate_retries(rows: Sequence[RetryRow], *, threshold: MarginThreshold, control: RetryControl = "threshold") -> dict:
    """Simulate full-answer restart with a frozen R24 threshold and aggregate trigger/correction/cost outcomes."""
    if control not in {"threshold", "never", "always"}:
        raise ValueError(f"unsupported retry control: {control!r}")
    if not rows:
        raise ValueError("at least one retry row is required")
    seen: set[str] = set()
    overlap = threshold.fit_group_ids & {row.group_id for row in rows}
    if overlap:
        raise ValueError(f"threshold fit groups overlap retry evaluation groups: {sorted(overlap)!r}")
    for row in rows:
        if not row.row_id or row.row_id in seen:
            raise ValueError(f"row_id must be non-empty and unique: {row.row_id!r}")
        seen.add(row.row_id)
        if not row.group_id:
            raise ValueError(f"group_id must be non-empty for row {row.row_id!r}")
        if not isinstance(row.baseline_correct, bool) or not isinstance(row.constrained_correct, bool):
            raise TypeError(f"correctness labels must be bool for row {row.row_id!r}")
        if row.fallback_count < 0:
            raise ValueError(f"fallback_count cannot be negative for row {row.row_id!r}")
        for runtime in (row.baseline_runtime_ms, row.constrained_runtime_ms):
            if not math.isfinite(runtime) or runtime < 0:
                raise ValueError(f"runtime costs must be finite and nonnegative for row {row.row_id!r}")
        if row.margin is not None and not math.isfinite(row.margin):
            raise ValueError(f"margin must be finite or None for row {row.row_id!r}")
        if len(row.baseline_output) == 0 or len(row.constrained_output) == 0:
            raise ValueError(f"decoder outputs must be non-empty for row {row.row_id!r}")
    triggered = [
        control == "always" or (control == "threshold" and row.margin is not None and row.margin <= threshold.threshold)
        for row in rows
    ]
    baseline_correct = sum(row.baseline_correct for row in rows)
    final_correct = sum(row.constrained_correct if retry else row.baseline_correct
                        for row, retry in zip(rows, triggered, strict=True))
    both = sum(retry and row.baseline_correct and row.constrained_correct for row, retry in zip(rows, triggered, strict=True))
    corrected = sum(retry and not row.baseline_correct and row.constrained_correct
                    for row, retry in zip(rows, triggered, strict=True))
    broken = sum(retry and row.baseline_correct and not row.constrained_correct
                 for row, retry in zip(rows, triggered, strict=True))
    # Both answers are generated on a triggered full-answer retry, so the retry's full token count is additional work.
    extra_tokens = sum(len(row.constrained_output) for row, retry in zip(rows, triggered, strict=True) if retry)
    extra_runtime_ms = sum(row.constrained_runtime_ms for row, retry in zip(rows, triggered, strict=True) if retry)
    results = []
    for row, retry in zip(rows, triggered, strict=True):
        output = row.constrained_output if retry else row.baseline_output
        # The no-retry path is an exact identity control, including token sequence and correctness.
        results.append({"row_id": row.row_id, "retried": retry, "output": list(output),
                        "correct": row.constrained_correct if retry else row.baseline_correct,
                        "fallback_count": row.fallback_count if retry else 0})
    return {"label": "[host]", "restart_policy": "full_answer", "control": control,
            "threshold": threshold.threshold if control == "threshold" else None,
            "threshold_fit_groups": sorted(threshold.fit_group_ids), "rows_total": len(rows),
            "triggered_rows": sum(triggered), "trigger_rate": sum(triggered) / len(rows),
            "baseline_correct": baseline_correct, "final_correct": final_correct,
            "corrected_pairs": corrected, "broken_pairs": broken,
            "unchanged_correct_pairs": both, "fallbacks": sum(row.fallback_count for row, retry in zip(rows, triggered, strict=True) if retry),
            "extra_generated_tokens": extra_tokens, "extra_runtime_ms": extra_runtime_ms, "rows": results}

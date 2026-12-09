"""Verified dream generator (O38 / R38) [host].

Turns approved candidate rows into training rows only when the evaluator reproduces the claimed answer. Generation
never trains: it returns rows and a rejection log. Replay quota: a training batch must contain at least 70% replay
rows (rows from the current training mix), rounded up, so failure-bucket additions stay at most 30% per batch.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from reference.stage3_calc_evaluator import CalcRangeError, CalcSyntaxError, evaluate_expression

REPLAY_FRACTION_NUMERATOR = 7
REPLAY_FRACTION_DENOMINATOR = 10
REPLAY_SOURCE = "replay"
FAILURE_BUCKET_SOURCE = "failure_bucket"
KNOWN_BATCH_SOURCES = (REPLAY_SOURCE, FAILURE_BUCKET_SOURCE)


class ReplayQuotaViolation(ValueError):
    """A training batch has fewer replay rows than the 70% quota requires."""


@dataclass(frozen=True)
class DreamBatch:
    accepted_rows: list[dict] = field(default_factory=list)
    rejected: list[tuple[dict, str]] = field(default_factory=list)
    duplicate_count: int = 0


def replay_quota_required(batch_size_rows: int) -> int:
    """Smallest number of replay rows allowed: ceil(0.7 * n), computed in integers."""
    if batch_size_rows < 1:
        raise ValueError(f"batch size must be at least 1, got {batch_size_rows}")
    return -(-REPLAY_FRACTION_NUMERATOR * batch_size_rows // REPLAY_FRACTION_DENOMINATOR)


def check_replay_quota(sampled_row_sources: Sequence[str]) -> None:
    """Refuse a training batch whose sampled rows have fewer replay rows than the quota.

    sampled_row_sources holds one label per sampled row occurrence in the batch (repeats count separately).
    """
    unknown = sorted({source for source in sampled_row_sources if source not in KNOWN_BATCH_SOURCES})
    if unknown:
        raise ValueError(f"unknown batch row source labels: {unknown}")
    if not sampled_row_sources:
        raise ValueError("a training batch must contain at least one sampled row")
    replay_count = sum(1 for source in sampled_row_sources if source == REPLAY_SOURCE)
    required = replay_quota_required(len(sampled_row_sources))
    if replay_count < required:
        raise ReplayQuotaViolation(
            f"replay rows {replay_count} of {len(sampled_row_sources)} is below the quota of {required}"
        )


def _evaluate_claimed_answer(expression: str, claimed_answer: str) -> str | None:
    """Return None when the evaluator reproduces the claimed answer, else the rejection reason."""
    try:
        result = evaluate_expression(expression)
    except (CalcSyntaxError, CalcRangeError):
        return "evaluator_error"
    if str(result) != claimed_answer:
        return "answer_mismatch"
    return None


def generate_verified_dream_rows(
    candidates: Iterable[Mapping], *, held_out_expressions: set[str]
) -> DreamBatch:
    """Keep only candidates whose claimed answer the evaluator reproduces; report duplicates and held-out leaks.

    Each candidate needs prompt, expression, claimed_answer, bucket and provenance. Duplicates are keyed by the
    expression text. A candidate whose expression appears in held_out_expressions is rejected as a leak.
    """
    accepted: list[dict] = []
    rejected: list[tuple[dict, str]] = []
    seen_expressions: set[str] = set()
    duplicate_count = 0
    for candidate in candidates:
        row = dict(candidate)
        expression = row["expression"]
        if expression in held_out_expressions:
            rejected.append((row, "held_out_leak"))
            continue
        if expression in seen_expressions:
            duplicate_count += 1
            rejected.append((row, "duplicate"))
            continue
        reason = _evaluate_claimed_answer(expression, row["claimed_answer"])
        if reason is not None:
            rejected.append((row, reason))
            continue
        seen_expressions.add(expression)
        accepted.append({"prompt": row["prompt"], "expression": expression,
                         "answer": row["claimed_answer"], "bucket": row["bucket"],
                         "provenance": row["provenance"]})
    return DreamBatch(accepted_rows=accepted, rejected=rejected, duplicate_count=duplicate_count)

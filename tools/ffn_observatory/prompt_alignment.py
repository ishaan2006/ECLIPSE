"""Deterministic token alignment and metric comparison for captured prompts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TokenObservation:
    """One captured token position and optional captured bank values."""

    token_id: int
    values: Mapping[str, float | int | None]
    expert: int | None = None
    eligible: bool = True


@dataclass(frozen=True)
class AlignedTokenPair:
    left_index: int | None
    right_index: int | None
    token_id: int | None
    left_values: Mapping[str, float | int | None] | None
    right_values: Mapping[str, float | int | None] | None
    routing_changed: bool
    left_expert: int | None
    right_expert: int | None
    value_deltas: Mapping[str, float | int | None]


@dataclass(frozen=True)
class AlignmentResult:
    aligned_pairs: tuple[AlignedTokenPair, ...]
    routing_changes: tuple[int, ...]
    value_deltas: tuple[Mapping[str, float | int | None], ...]
    enabled: bool = True
    reason: str | None = None
    mode: str = "token_lcs"


@dataclass(frozen=True)
class CompatibilityReport:
    """Gate report verifying required compatibility before direct metric deltas."""

    compatible: bool
    allow_direct_deltas: bool
    mismatches: tuple[str, ...]
    left_metadata: Mapping[str, Any]
    right_metadata: Mapping[str, Any]


@dataclass(frozen=True)
class CorrectnessAnnotation:
    """Provenance for correctness labels; never inferred from text wording."""

    status: str
    source: str  # "saved_evaluator" or "explicit_annotation"
    evaluator_version: str | None = None
    notes: str | None = None


def validate_correctness_label(
    label: str,
    source: str,
    *,
    evaluator_version: str | None = None,
    notes: str | None = None,
) -> CorrectnessAnnotation:
    """Ensure a correctness label originates from a saved evaluator or explicit annotation."""
    if source not in ("saved_evaluator", "explicit_annotation"):
        raise ValueError(
            f"correctness label must come from 'saved_evaluator' or 'explicit_annotation', got {source!r}"
        )
    return CorrectnessAnnotation(
        status=label,
        source=source,
        evaluator_version=evaluator_version,
        notes=notes,
    )


def evaluate_comparison_compatibility(
    left_metadata: Mapping[str, Any],
    right_metadata: Mapping[str, Any],
) -> CompatibilityReport:
    """Check adapter semantics, epsilon, stage, and scope for direct metric deltas."""
    mismatches = []
    # Check adapter semantics
    left_adapter = left_metadata.get("adapter_id") or left_metadata.get("adapter_semantics")
    right_adapter = right_metadata.get("adapter_id") or right_metadata.get("adapter_semantics")
    if left_adapter != right_adapter:
        mismatches.append(f"adapter mismatch: {left_adapter!r} vs {right_adapter!r}")

    # Check epsilon
    left_eps = left_metadata.get("epsilon")
    right_eps = right_metadata.get("epsilon")
    if left_eps != right_eps:
        mismatches.append(f"epsilon mismatch: {left_eps!r} vs {right_eps!r}")

    # Check stage
    left_stage = left_metadata.get("stage")
    right_stage = right_metadata.get("stage")
    if left_stage != right_stage:
        mismatches.append(f"stage mismatch: {left_stage!r} vs {right_stage!r}")

    # Check scope
    left_scope = left_metadata.get("scope")
    right_scope = right_metadata.get("scope")
    if left_scope != right_scope:
        mismatches.append(f"scope mismatch: {left_scope!r} vs {right_scope!r}")

    compatible = len(mismatches) == 0
    return CompatibilityReport(
        compatible=compatible,
        allow_direct_deltas=compatible,
        mismatches=tuple(mismatches),
        left_metadata=dict(left_metadata),
        right_metadata=dict(right_metadata),
    )


@dataclass(frozen=True)
class PromptComparisonSpecification:
    """Immutable specification for a prompt comparison."""

    left_run_id: str
    left_sample_id: str
    right_run_id: str
    right_sample_id: str
    alignment_mode: str
    compatibility: CompatibilityReport
    alignment: AlignmentResult
    evaluator_annotation: CorrectnessAnnotation | None = None


def align_prompt_tokens(
    left: tuple[TokenObservation, ...] | list[TokenObservation],
    right: tuple[TokenObservation, ...] | list[TokenObservation],
    *,
    left_tokenizer_fingerprint: str,
    right_tokenizer_fingerprint: str,
    max_alignment_length: int = 4096,
    compatibility: CompatibilityReport | None = None,
) -> AlignmentResult:
    """Align token IDs with deterministic LCS; ties prefer advancing the left side.

    Insertions and deletions are represented by a null side. Routing changes retain
    both side values but intentionally have no numeric delta. Direct deltas require
    compatible adapter semantics, epsilon, stage, and scope.
    """
    if not left_tokenizer_fingerprint or not right_tokenizer_fingerprint:
        raise ValueError("tokenizer fingerprints must be nonempty")
    if left_tokenizer_fingerprint != right_tokenizer_fingerprint:
        return AlignmentResult((), (), (), False, "tokenizer fingerprints differ; automatic token alignment disabled")
    if max_alignment_length <= 0:
        raise ValueError("max_alignment_length must be positive")
    if max(len(left), len(right)) > max_alignment_length:
        return AlignmentResult((), (), (), False, f"prompt exceeds maximum automatic alignment length ({max_alignment_length}); use manual spans")

    allow_deltas = compatibility is None or compatibility.allow_direct_deltas

    n, m = len(left), len(right)
    # LCS uses O(n*m) cells, bounded by max_alignment_length above.
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            table[i][j] = 1 + table[i + 1][j + 1] if left[i].token_id == right[j].token_id else max(table[i + 1][j], table[i][j + 1])

    pairs: list[tuple[int | None, int | None]] = []
    i = j = 0
    while i < n and j < m:
        if left[i].token_id == right[j].token_id:
            pairs.append((i, j))
            i += 1
            j += 1
        elif table[i + 1][j] >= table[i][j + 1]:  # stable tie: consume left (deletion)
            pairs.append((i, None))
            i += 1
        else:
            pairs.append((None, j))
            j += 1
    pairs.extend((k, None) for k in range(i, n))
    pairs.extend((None, k) for k in range(j, m))

    aligned: list[AlignedTokenPair] = []
    changed: list[int] = []
    deltas: list[Mapping[str, float | int | None]] = []
    for li, ri in pairs:
        lo = left[li] if li is not None else None
        ro = right[ri] if ri is not None else None
        routing_changed = bool(lo and ro and lo.expert != ro.expert)
        pair_deltas: dict[str, float | int | None] = {}
        if allow_deltas and lo is not None and ro is not None and lo.eligible and ro.eligible and not routing_changed:
            for metric in sorted(lo.values.keys() & ro.values.keys()):
                lv, rv = lo.values[metric], ro.values[metric]
                pair_deltas[metric] = None if lv is None or rv is None else rv - lv
        index = len(aligned)
        if routing_changed:
            changed.append(index)
        aligned.append(AlignedTokenPair(
            li, ri, lo.token_id if lo is not None else ro.token_id if ro is not None else None,
            lo.values if lo is not None else None, ro.values if ro is not None else None,
            routing_changed, lo.expert if lo is not None else None, ro.expert if ro is not None else None,
            pair_deltas,
        ))
        deltas.append(pair_deltas)
    return AlignmentResult(tuple(aligned), tuple(changed), tuple(deltas))


def compare_manual_spans(
    left: Sequence[TokenObservation],
    right: Sequence[TokenObservation],
    spans: Sequence[tuple[tuple[int, int], tuple[int, int]]],
    *,
    compatibility: CompatibilityReport | None = None,
) -> AlignmentResult:
    """Compare user-selected manual spans without requiring token matching.

    Each span pair is ((left_start, left_end), (right_start, right_end)) with
    half-open slice indices.
    """
    allow_deltas = compatibility is None or compatibility.allow_direct_deltas
    aligned: list[AlignedTokenPair] = []
    changed: list[int] = []
    deltas: list[Mapping[str, float | int | None]] = []

    for (ls, le), (rs, re) in spans:
        span_len = max(max(0, le - ls), max(0, re - rs))
        for offset in range(span_len):
            li = ls + offset if ls + offset < le else None
            ri = rs + offset if rs + offset < re else None
            lo = left[li] if li is not None and li < len(left) else None
            ro = right[ri] if ri is not None and ri < len(right) else None
            routing_changed = bool(lo and ro and lo.expert != ro.expert)
            pair_deltas: dict[str, float | int | None] = {}
            if allow_deltas and lo is not None and ro is not None and lo.eligible and ro.eligible and not routing_changed:
                for metric in sorted(lo.values.keys() & ro.values.keys()):
                    lv, rv = lo.values[metric], ro.values[metric]
                    pair_deltas[metric] = None if lv is None or rv is None else rv - lv
            index = len(aligned)
            if routing_changed:
                changed.append(index)
            aligned.append(AlignedTokenPair(
                li, ri,
                lo.token_id if lo is not None else ro.token_id if ro is not None else None,
                lo.values if lo is not None else None,
                ro.values if ro is not None else None,
                routing_changed,
                lo.expert if lo is not None else None,
                ro.expert if ro is not None else None,
                pair_deltas,
            ))
            deltas.append(pair_deltas)

    return AlignmentResult(tuple(aligned), tuple(changed), tuple(deltas), enabled=True, mode="manual_span")

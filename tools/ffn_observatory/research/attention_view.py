"""O14 attention view: pointer-hit rate and attention mass on source positions, from saved attention probabilities.

Reads arrays only; it runs no model. Input is a float array [heads, query, key] of softmax probabilities.
Before scoring, the input is refused (ValueError) unless it is causal (no mass on future keys, tolerance 1e-9) and
every row sums to 1 (tolerance 1e-4).

For each head and each scored query, with a set of source key positions for that query:
- argmax_key: the key with the largest probability. Exact ties resolve to the smallest key index (numpy argmax).
- pointer_hit: argmax_key is one of the source keys.
- source_attention_mass: the probability summed over the source keys.

Queries with an empty source set are not scored; they are counted in `queries_without_sources`.
Source sets come from copy_alignment: for a repeated digit, every candidate copy is a source, so attention to any
copy counts as a hit.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from tools.ffn_observatory.research.copy_alignment import CopyAlignment

ATTENTION_VIEW_VERSION = "attention-view-v1"
LOW_ATTENTION_INTERPRETATION = (
    "Attention mass is an observed routing weight; low attention is not evidence of low causal importance. "
    "Causal importance requires a separate intervention."
)
_FUTURE_TOLERANCE = 1e-9
_ROW_SUM_TOLERANCE = 1e-4


@dataclass(frozen=True)
class PointerEntry:
    head: int
    query: int
    argmax_key: int
    pointer_hit: bool
    source_attention_mass: float


@dataclass(frozen=True)
class AttentionView:
    version: str
    per_head_per_query: tuple[dict[int, PointerEntry], ...]
    pointer_hit_rate_per_head: tuple[float, ...]
    mean_source_attention_mass_per_head: tuple[float, ...]
    queries_without_sources: int
    interpretation_note: str


def _validated_probabilities(probabilities: np.ndarray) -> np.ndarray:
    array = np.asarray(probabilities, dtype=np.float64)
    if array.ndim != 3 or array.shape[1] != array.shape[2]:
        raise ValueError(f"probabilities must have shape [heads, query, key] with square query/key, got {array.shape}")
    if not np.all(np.isfinite(array)) or np.any(array < -_FUTURE_TOLERANCE):
        raise ValueError("attention probabilities must be finite and non-negative")
    upper_triangle = np.triu(array, k=1)
    if np.any(np.abs(upper_triangle) > _FUTURE_TOLERANCE):
        raise ValueError("attention puts non-zero probability on a future position (causal mask violated)")
    row_sums = array.sum(axis=2)
    if np.any(np.abs(row_sums - 1.0) > _ROW_SUM_TOLERANCE):
        raise ValueError("every attention row must sum to 1 within 1e-4")
    return array


def validate_head_identity(head_ids: tuple[str, ...] | list[str], head_count: int) -> tuple[str, ...]:
    """Require caller-supplied arrays to identify each actual head uniquely and in array order."""
    if not isinstance(head_ids, (tuple, list)) or len(head_ids) != head_count:
        raise ValueError(f"head_ids must identify all {head_count} probability heads")
    if any(not isinstance(head_id, str) or not head_id.strip() for head_id in head_ids):
        raise ValueError("each head identity must be a non-empty string")
    if len(set(head_ids)) != len(head_ids):
        raise ValueError("head identities must be unique")
    return tuple(head_ids)


def attention_view_for_digit_queries(
    probabilities: np.ndarray, source_key_sets_by_query: Mapping[int, frozenset[int]], *,
    head_ids: tuple[str, ...] | list[str] | None = None
) -> AttentionView:
    """Score every head at each query that has a non-empty source set. See module docstring for the rules."""
    array = _validated_probabilities(probabilities)
    heads, length, _ = array.shape
    if head_ids is not None:
        validate_head_identity(head_ids, heads)
    per_head: list[dict[int, PointerEntry]] = [{} for _ in range(heads)]
    queries_without_sources = 0
    for query, source_keys in sorted(source_key_sets_by_query.items()):
        if not 0 <= query < length:
            raise ValueError(f"query position {query} is outside the sequence of length {length}")
        if not source_keys:
            queries_without_sources += 1
            continue
        for key in source_keys:
            if not 0 <= key < length:
                raise ValueError(f"source key {key} is outside the sequence of length {length}")
        sorted_sources = sorted(source_keys)
        for head in range(heads):
            row = array[head, query]
            argmax_key = int(np.argmax(row))
            per_head[head][query] = PointerEntry(
                head=head,
                query=query,
                argmax_key=argmax_key,
                pointer_hit=argmax_key in source_keys,
                source_attention_mass=float(row[sorted_sources].sum()),
            )
    if heads == 0 or len(per_head[0]) == 0:
        raise ValueError("no query has a non-empty source set, so there is nothing to score")
    hit_rates = tuple(
        float(np.mean([entry.pointer_hit for entry in per_head[head].values()])) for head in range(heads)
    )
    mean_masses = tuple(
        float(np.mean([entry.source_attention_mass for entry in per_head[head].values()])) for head in range(heads)
    )
    return AttentionView(
        version=ATTENTION_VIEW_VERSION,
        per_head_per_query=tuple(per_head),
        pointer_hit_rate_per_head=hit_rates,
        mean_source_attention_mass_per_head=mean_masses,
        queries_without_sources=queries_without_sources,
        interpretation_note=LOW_ATTENTION_INTERPRETATION,
    )


def source_key_sets_for_digit_queries(
    alignment: CopyAlignment,
    expression_digit_query_positions: tuple[int, ...],
    prompt_digit_key_positions: tuple[int, ...],
) -> dict[int, frozenset[int]]:
    """Source key set for each expression digit query. Candidates map to prompt digit token positions."""
    if len(expression_digit_query_positions) != len(alignment.digits):
        raise ValueError(
            f"{len(expression_digit_query_positions)} query positions for {len(alignment.digits)} expression digits"
        )
    source_key_sets: dict[int, frozenset[int]] = {}
    for query_position, digit in zip(expression_digit_query_positions, alignment.digits, strict=True):
        keys: set[int] = set()
        for prompt_digit_index in digit.candidate_prompt_digit_indices:
            if not 0 <= prompt_digit_index < len(prompt_digit_key_positions):
                raise ValueError(f"prompt digit index {prompt_digit_index} has no key position")
            keys.add(prompt_digit_key_positions[prompt_digit_index])
        source_key_sets[query_position] = frozenset(keys)
    return source_key_sets


@dataclass(frozen=True)
class AlignedAttentionComparison:
    """Paired probabilities on matching token spans; None means the cell has no defensible correspondence."""

    cells: dict[tuple[int, int, int, int], tuple[float, float, float] | None]
    unmatched_cells: int


def compare_aligned_attention(
    base_probabilities: np.ndarray,
    variant_probabilities: np.ndarray,
    *,
    base_token_spans: tuple[tuple[int, int], ...],
    variant_token_spans: tuple[tuple[int, int], ...],
    base_analysis_sites: tuple[int, ...],
    variant_analysis_sites: tuple[int, ...],
) -> AlignedAttentionComparison:
    """Compare only cells whose query and key spans correspond exactly in both probes.

    Cell keys are (head, base_query, base_key, variant_key). A missing/ambiguous match is None, never numeric zero.
    Analysis sites are paired by tuple order and must have identical counts.
    """
    base = _validated_probabilities(base_probabilities)
    variant = _validated_probabilities(variant_probabilities)
    if base.shape[0] != variant.shape[0]:
        raise ValueError("attention comparisons require the same number of observed heads")
    if base.shape[1] != len(base_token_spans) or variant.shape[1] != len(variant_token_spans):
        raise ValueError("token span count must match each attention sequence length")
    if len(base_analysis_sites) != len(variant_analysis_sites):
        raise ValueError("analysis sites must be explicitly paired")
    def unique_span_positions(spans: tuple[tuple[int, int], ...]) -> dict[tuple[int, int], int]:
        positions: dict[tuple[int, int], int] = {}
        duplicates: set[tuple[int, int]] = set()
        for index, span in enumerate(spans):
            if len(span) != 2 or span[0] < 0 or span[1] <= span[0]:
                raise ValueError(f"invalid token character span {span!r}")
            if span in positions:
                duplicates.add(span)
            positions[span] = index
        for duplicate in duplicates:
            positions.pop(duplicate, None)
        return positions
    unique_span_positions(base_token_spans)  # validate duplicate/invalid base spans consistently
    variant_positions = unique_span_positions(variant_token_spans)
    cells: dict[tuple[int, int, int, int], tuple[float, float, float] | None] = {}
    unmatched = 0
    for base_query, variant_query in zip(base_analysis_sites, variant_analysis_sites, strict=True):
        if not (0 <= base_query < base.shape[1] and 0 <= variant_query < variant.shape[1]):
            raise ValueError("analysis site is outside its attention sequence")
        for head in range(base.shape[0]):
            for base_key in range(base_query + 1):
                span = base_token_spans[base_key]
                variant_key = variant_positions.get(span)
                if variant_key is None or variant_key > variant_query:
                    key = (head, base_query, base_key, -1)
                    cells[key] = None
                    unmatched += 1
                else:
                    key = (head, base_query, base_key, variant_key)
                    before = float(base[head, base_query, base_key])
                    after = float(variant[head, variant_query, variant_key])
                    cells[key] = (before, after, after - before)
    return AlignedAttentionComparison(cells, unmatched)

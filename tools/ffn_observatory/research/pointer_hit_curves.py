"""R64 pointer-hit curves over copy alignments. All records are host-side diagnostics [host]."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from tools.ffn_observatory.research.attention_view import (
    _validated_probabilities,
    validate_head_identity,
)
from tools.ffn_observatory.research.statistics import PairedRow, paired_bucket_bootstrap_intervals


@dataclass(frozen=True)
class PointerCurveObservation:
    row_id: str
    digit_index: int
    number_length: int
    pointer_hit: bool | None
    source_attention_mass: float | None
    ambiguous: bool


def pointer_hit_curves(
    rows: Sequence[dict[str, Any]],
    *,
    head_ids: Sequence[str],
    resamples: int = 1000,
    seed: int = 0,
    confidence_percent: float = 95.0,
) -> dict[str, Any]:
    """Aggregate validated row/head attention by digit position and number length.

    Each row has row_id, probabilities [heads, query, key], head_ids in array order, and digits. Each digit
    has digit_index, number_length, query, source_keys, and optional ambiguous flag. Empty source sets and
    ambiguous alignments are retained as opportunities but have null metrics. Ties use NumPy's smallest-key rule.
    Bootstrap samples source rows, preserving all digit observations within each row as one cluster.
    """
    if not rows:
        raise ValueError("at least one observation row is required")
    if len(set(head_ids)) != len(head_ids) or any(not isinstance(h, str) or not h.strip() for h in head_ids):
        raise ValueError("head_ids must be unique non-empty identities")
    observations: list[PointerCurveObservation] = []
    seen_rows: set[str] = set()
    for record in rows:
        row_id = record.get("row_id")
        if not isinstance(row_id, str) or not row_id or row_id in seen_rows:
            raise ValueError("row_id must be a unique non-empty string")
        seen_rows.add(row_id)
        probabilities = _validated_probabilities(record.get("probabilities"))
        actual_head_ids = validate_head_identity(record.get("head_ids", ()), probabilities.shape[0])
        if tuple(head_ids) != actual_head_ids:
            raise ValueError("record head identities do not match requested head identities in array order")
        for digit in record.get("digits", ()):
            index, length, query = digit.get("digit_index"), digit.get("number_length"), digit.get("query")
            if type(index) is not int or index < 0 or type(length) is not int or length < 1 or index >= length:
                raise ValueError("digit_index and number_length must describe a valid zero-based digit position")
            if type(query) is not int or not 0 <= query < probabilities.shape[1]:
                raise ValueError("query position is outside the attention sequence")
            source_keys = digit.get("source_keys")
            if not isinstance(source_keys, (tuple, list, set, frozenset)):
                raise TypeError("source_keys must be an explicit sequence or set")
            sources = frozenset(source_keys)
            if any(type(key) is not int or key < 0 or key >= probabilities.shape[2] or key > query for key in sources):
                raise ValueError("source keys must be valid causal key positions")
            ambiguous = digit.get("ambiguous", False)
            if type(ambiguous) is not bool:
                raise ValueError("ambiguous must be a boolean")
            if ambiguous or not sources:
                observations.append(PointerCurveObservation(row_id, index, length, None, None, ambiguous))
                continue
            for head, head_id in enumerate(actual_head_ids):
                vector = probabilities[head, query]
                hit = bool(int(np.argmax(vector)) in sources)
                mass = float(vector[list(sources)].sum())
                observations.append(PointerCurveObservation(f"{row_id}/{head_id}", index, length, hit, mass, False))

    grouped: dict[tuple[int, int, str], list[PointerCurveObservation]] = defaultdict(list)
    for item in observations:
        # Null source alignments are counted once, independently of unavailable head data.
        identities = head_ids if item.pointer_hit is not None else ("all-heads-unavailable",)
        for head_id in identities:
            grouped[(item.digit_index, item.number_length, head_id)].append(item)

    curves = []
    for (digit_index, number_length, head_id), bucket in sorted(grouped.items()):
        eligible = [item for item in bucket if item.pointer_hit is not None]
        hit_count = sum(item.pointer_hit is True for item in eligible)
        mass_sum = sum(item.source_attention_mass for item in eligible if item.source_attention_mass is not None)
        interval_rows = [
            PairedRow(
                row_id=f"{ordinal}:{item.row_id}", bucket="cell", cluster_id=item.row_id.split("/", 1)[0],
                incumbent=False, candidate=bool(item.pointer_hit),
            )
            for ordinal, item in enumerate(eligible)
        ]
        interval = None
        if interval_rows:
            interval = paired_bucket_bootstrap_intervals(
                interval_rows, resampling_unit="cluster", resamples=resamples, seed=seed,
                confidence_percent=confidence_percent, minimum_units_per_bucket=1,
            )["buckets"]["cell"]["candidate_accuracy_interval"]
        curves.append({
            "digit_index": digit_index,
            "number_length": number_length,
            "head_id": None if head_id == "all-heads-unavailable" else head_id,
            "opportunities": len(bucket),
            "eligible_alignments": len(eligible),
            "ambiguous_alignments": sum(item.ambiguous for item in bucket),
            "unavailable_source_alignments": sum(item.pointer_hit is None and not item.ambiguous for item in bucket),
            "pointer_hit_count": hit_count if eligible else None,
            "pointer_hit_rate": hit_count / len(eligible) if eligible else None,
            "pointer_hit_rate_interval": interval,
            "source_attention_mass_mean": mass_sum / len(eligible) if eligible else None,
            "tie_policy": "smallest_key_index",
        })
    return {
        "label": "[host]",
        "version": "pointer-hit-curves-v1",
        "interval_method": "R116 seeded row-cluster percentile bootstrap",
        "resamples": resamples,
        "seed": seed,
        "confidence_percent": confidence_percent,
        "head_ids": list(head_ids),
        "curves": curves,
    }

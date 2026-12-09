"""Conservative class transitions between two classified runs (R60).

Rows are joined by stable ``row_id``. Each run is labelled with the same caller
supplied taxonomy version; ``correct``, ``unknown`` and ``missing`` are reserved
outcomes. Unavailable classification is never coerced to incorrect.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

MIGRATION_VERSION = "class-migration-v1"
CORRECT = "correct"
UNKNOWN = "unknown"
MISSING = "missing"
_RESERVED = frozenset({CORRECT, UNKNOWN, MISSING})


def _rows_by_id(rows: Sequence[Mapping], side: str, taxonomy: frozenset[str]) -> dict[str, Mapping]:
    result: dict[str, Mapping] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError(f"{side} rows must be mappings")
        row_id = row.get("row_id")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError(f"{side} row_id must be a non-empty string")
        if row_id in result:
            raise ValueError(f"duplicate {side} row_id: {row_id!r}")
        result[row_id] = row
    return result


def _outcome(row: Mapping | None, taxonomy: frozenset[str]) -> str:
    if row is None:
        return MISSING
    if row.get("correct") is True:
        return CORRECT
    label = row.get("primary_class")
    if label is None:
        return UNKNOWN
    if label == UNKNOWN:
        return UNKNOWN
    if not isinstance(label, str) or label not in taxonomy:
        raise ValueError(f"primary_class {label!r} is not in the fixed taxonomy")
    return label


def class_migration_table(
    baseline: Sequence[Mapping],
    candidate: Sequence[Mapping],
    *,
    taxonomy_version: str,
    baseline_taxonomy_version: str,
    candidate_taxonomy_version: str,
    taxonomy: Sequence[str],
) -> dict:
    """Return a full row-conserving transition matrix and margins.

    ``taxonomy`` contains primary failure labels only. A correct row is mapped
    from the explicit boolean field; a missing/unknown class stays distinct.
    If both runs omit a row it is outside the union and is not counted.
    """
    if not isinstance(taxonomy_version, str) or not taxonomy_version:
        raise ValueError("taxonomy_version must be non-empty")
    if baseline_taxonomy_version != candidate_taxonomy_version or baseline_taxonomy_version != taxonomy_version:
        raise ValueError("taxonomy version mismatch between requested, baseline and candidate")
    labels = tuple(taxonomy)
    if not labels or any(not isinstance(label, str) or not label or label in _RESERVED for label in labels):
        raise ValueError("taxonomy must contain non-empty, non-reserved labels")
    if len(set(labels)) != len(labels):
        raise ValueError("taxonomy labels must be unique")
    allowed = frozenset(labels)
    base = _rows_by_id(baseline, "baseline", allowed)
    cand = _rows_by_id(candidate, "candidate", allowed)
    transitions: Counter[tuple[str, str]] = Counter()
    for row_id in base.keys() | cand.keys():
        transitions[_outcome(base.get(row_id), allowed), _outcome(cand.get(row_id), allowed)] += 1

    outcomes = (*labels, CORRECT, UNKNOWN, MISSING)
    matrix = {source: {target: transitions[source, target] for target in outcomes} for source in outcomes}
    outgoing = {source: sum(targets.values()) for source, targets in matrix.items()}
    incoming = {target: sum(matrix[source][target] for source in outcomes) for target in outcomes}
    paired_rows = len(base.keys() | cand.keys())
    if sum(outgoing.values()) != paired_rows or sum(incoming.values()) != paired_rows:
        raise AssertionError("class migration totals do not conserve the joined row union")
    return {
        "schema": MIGRATION_VERSION,
        "taxonomy_version": taxonomy_version,
        "taxonomy": list(labels),
        "primary_category_rule": "use explicit correct=true; otherwise primary_class; absent class is unknown",
        "row_count": paired_rows,
        "baseline_only_row_count": len(base.keys() - cand.keys()),
        "candidate_only_row_count": len(cand.keys() - base.keys()),
        "matrix": matrix,
        "outgoing_totals": outgoing,
        "incoming_totals": incoming,
    }

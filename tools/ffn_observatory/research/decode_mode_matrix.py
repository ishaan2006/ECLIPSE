"""R97: exact per-row decode-mode consistency counts. [host-int]

The reducer consumes R27 records and never infers correctness from token origins.
Optional ``origin_outcomes`` must carry independently scored origin-specific
verdicts; absent or null values remain unknown and origins are kept separate.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from tools.ffn_observatory.research.decode_modes import (
    ALL_ORIGINS,
    DECODE_MODES,
    _records_by_row_and_mode,
    _validate_mode,
)

OUTCOMES = (True, False, None)


def _validate_inputs(
    records: Sequence[Mapping[str, Any]], expected_row_ids: Sequence[str], modes: Sequence[str]
) -> dict[tuple[str, str], dict[str, Any]]:
    if len(set(expected_row_ids)) != len(expected_row_ids):
        raise ValueError("expected_row_ids contains duplicates")
    if not modes or len(set(modes)) != len(modes):
        raise ValueError("modes must be a non-empty sequence without duplicates")
    for mode in modes:
        _validate_mode(mode)
    indexed = _records_by_row_and_mode(records)
    expected = set(expected_row_ids)
    unexpected = sorted({row_id for row_id, _ in indexed if row_id not in expected})
    if unexpected:
        raise ValueError(f"records for rows outside expected_row_ids: {unexpected[:5]}")
    missing_modes = sorted({mode for _, mode in indexed if mode not in modes})
    if missing_modes:
        raise ValueError(f"records contain modes outside requested modes: {missing_modes}")
    return indexed


def _origin_outcome(record: Mapping[str, Any] | None, origin: str) -> bool | None:
    if record is None:
        return None
    values = record.get("origin_outcomes")
    if values is None:
        return None
    if not isinstance(values, Mapping):
        raise TypeError(f"row {record['row_id']!r}: origin_outcomes must be an object")
    unknown_origins = set(values) - set(ALL_ORIGINS)
    if unknown_origins:
        raise ValueError(f"row {record['row_id']!r}: unknown origin outcomes {sorted(unknown_origins)}")
    value = values.get(origin)
    if value is not None and type(value) is not bool:
        raise ValueError(f"row {record['row_id']!r}: outcome for {origin!r} must be true, false, or null")
    return value


def build_decode_mode_matrix(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_row_ids: Sequence[str],
    modes: Sequence[str] = DECODE_MODES,
) -> dict[str, Any]:
    """Return outcome combinations, pairwise transitions, and origin-separated counts.

    ``None`` is an unknown cell (missing record or unscored outcome), distinct
    from ``False``. Counts are over expected rows, including missing-mode rows.
    """
    indexed = _validate_inputs(records, expected_row_ids, modes)
    cells = {mode: {"correct": 0, "incorrect": 0, "unknown": 0} for mode in modes}
    combinations: dict[str, int] = {}
    transitions: dict[str, dict[str, int]] = {}
    origins = {
        origin: {mode: {"correct": 0, "incorrect": 0, "unknown": 0} for mode in modes}
        for origin in ALL_ORIGINS
    }

    for row_id in expected_row_ids:
        outcomes: dict[str, bool | None] = {}
        for mode in modes:
            record = indexed.get((row_id, mode))
            outcome = None if record is None else record["expression_correct"]
            if outcome is not None and type(outcome) is not bool:
                raise ValueError(f"row {row_id!r} mode {mode!r}: expression_correct must be true, false, or null")
            outcomes[mode] = outcome
            key = "unknown" if outcome is None else ("correct" if outcome else "incorrect")
            cells[mode][key] += 1
            for origin in ALL_ORIGINS:
                origin_value = _origin_outcome(record, origin)
                origin_key = "unknown" if origin_value is None else ("correct" if origin_value else "incorrect")
                origins[origin][mode][origin_key] += 1
        combo = "|".join("unknown" if outcomes[m] is None else ("correct" if outcomes[m] else "incorrect") for m in modes)
        combinations[combo] = combinations.get(combo, 0) + 1

    for left_index, left in enumerate(modes):
        for right in modes[left_index + 1 :]:
            counts = {"correct_to_correct": 0, "correct_to_incorrect": 0, "incorrect_to_correct": 0,
                      "incorrect_to_incorrect": 0, "unknown_involved": 0}
            for row_id in expected_row_ids:
                before = None if (row_id, left) not in indexed else indexed[(row_id, left)]["expression_correct"]
                after = None if (row_id, right) not in indexed else indexed[(row_id, right)]["expression_correct"]
                if before is None or after is None:
                    counts["unknown_involved"] += 1
                else:
                    label = ("correct" if before else "incorrect") + "_to_" + ("correct" if after else "incorrect")
                    counts[label] += 1
            transitions[f"{left}->{right}"] = counts

    return {
        "schema": "ffn-decode-mode-matrix-v1",
        "result_label": "[host-int]",
        "modes": list(modes),
        "expected_row_count": len(expected_row_ids),
        "per_mode": cells,
        "outcome_combinations": dict(sorted(combinations.items())),
        "pairwise_transitions": transitions,
        "origin_outcomes": origins,
        "origin_note": "Origin-specific verdicts are used only when explicitly supplied; no verdict is inferred or pooled across origins.",
        "mode_sensitivity_is_diagnostic": True,
    }

"""F119 flip-flop row flagger: rows whose correctness changes across matched seed replicates. [host]

Read-only. Input: {seed_name: {row_id: True | False | None}}. True = right, False = wrong, None = unscored.
A row id absent from a seed's run is a missing run, not a verdict.

A row is flagged when at least two of its seeds score it and the scored verdicts include both right and wrong.
Missing runs and unscored rows never count as a flip, and a row scored by only one seed cannot flip.

The accuracy with and without the flagged rows is reported for sensitivity only. It shows how much the flagged
rows move a seed's accuracy. It is not a gate and must not be used to choose a checkpoint or pass a gate.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

SENSITIVITY_ONLY_LABEL = "sensitivity only: not a gate, do not use to select a checkpoint"


def _scored_verdicts(seed_runs: Mapping[str, Mapping[str, bool | None]], row_id: str) -> list[bool]:
    return [bool(runs[row_id]) for runs in seed_runs.values() if row_id in runs and runs[row_id] is not None]


def _accuracy_over(
    seed_runs: Mapping[str, Mapping[str, bool | None]],
    rows_to_exclude: set[str],
) -> dict[str, float | None]:
    accuracy_by_seed: dict[str, float | None] = {}
    for seed_name, runs in seed_runs.items():
        scored = [
            bool(verdict) for row_id, verdict in runs.items() if verdict is not None and row_id not in rows_to_exclude
        ]
        accuracy_by_seed[seed_name] = (sum(scored) / len(scored)) if scored else None
    return accuracy_by_seed


def flag_flip_flop_rows(seed_runs: Mapping[str, Mapping[str, bool | None]]) -> dict[str, Any]:
    """Flag flip-flop rows across matched seed replicates and report accuracy with and without them."""
    if len(seed_runs) < 2:
        raise ValueError(f"flip-flop detection needs at least two seeds, got {len(seed_runs)}")
    for seed_name, runs in seed_runs.items():
        for row_id, verdict in runs.items():
            if verdict is not None and not isinstance(verdict, bool):
                raise ValueError(f"seed {seed_name!r} row {row_id!r}: verdict must be True, False or None")

    all_row_ids = sorted({row_id for runs in seed_runs.values() for row_id in runs})
    flagged_row_ids = []
    rows_with_missing_or_unscored_runs = []
    for row_id in all_row_ids:
        verdicts = _scored_verdicts(seed_runs, row_id)
        if len(verdicts) < len(seed_runs):
            rows_with_missing_or_unscored_runs.append(row_id)
        if len(verdicts) >= 2 and any(verdicts) and not all(verdicts):
            flagged_row_ids.append(row_id)

    flagged = set(flagged_row_ids)
    return {
        "label": SENSITIVITY_ONLY_LABEL,
        "sensitivity_only": True,
        "number_of_seeds": len(seed_runs),
        "flagged_row_ids": flagged_row_ids,
        "number_of_flagged_rows": len(flagged_row_ids),
        "rows_with_missing_or_unscored_runs": rows_with_missing_or_unscored_runs,
        "accuracy_with_flagged_rows": _accuracy_over(seed_runs, set()),
        "accuracy_without_flagged_rows": _accuracy_over(seed_runs, flagged),
    }

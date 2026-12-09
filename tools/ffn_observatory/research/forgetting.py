"""O36 forgetting tracker on a fixed development set [host].

row_categories fixes the probe universe and each row's category. checkpoint_outcomes maps step -> {row_id: True | False | None},
or None for a missing checkpoint. For each pair of consecutive PRESENT checkpoints, the tracker reports:
- gained:   wrong at the earlier step, right at the later step
- forgotten: right at the earlier step, wrong at the later step
- both_scored: rows scored (True or False) at both steps: this is the denominator for the transition counts
- unscored_in_either: rows that are None at either step (excluded from the denominator)
A missing checkpoint breaks the chain: no interval bridges it, and the missing steps are listed. Category accuracy at a
checkpoint is None when that category has no scored rows there (unknown, not zero or perfect).
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise


def build_forgetting_report(
    row_categories: Mapping[str, str],
    checkpoint_outcomes: Mapping[int, Mapping[str, bool | None] | None],
) -> dict:
    probe_id_set = set(row_categories)
    for step, outcomes in checkpoint_outcomes.items():
        if isinstance(step, bool) or not isinstance(step, int):
            raise TypeError(f"checkpoint step must be an int, got {step!r}")
        if outcomes is None:
            continue
        unknown_row_ids = sorted(set(outcomes) - probe_id_set)
        if unknown_row_ids:
            raise ValueError(f"checkpoint {step} reports rows outside the frozen dev set: {unknown_row_ids}")
        for row_id, value in outcomes.items():
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"checkpoint {step} row {row_id!r} must be True, False, or None")

    categories = sorted(set(row_categories.values()))
    steps = sorted(checkpoint_outcomes)
    missing_steps = [step for step in steps if checkpoint_outcomes[step] is None]

    checkpoints = []
    for step in steps:
        outcomes = checkpoint_outcomes[step]
        if outcomes is None:
            checkpoints.append({"step": step, "status": "missing", "accuracy_by_category": {}})
            continue
        accuracy_by_category = {}
        for category in categories:
            scored = [
                outcomes.get(row_id)
                for row_id, row_category in row_categories.items()
                if row_category == category and outcomes.get(row_id) is not None
            ]
            accuracy_by_category[category] = (sum(1 for value in scored if value) / len(scored)) if scored else None
        checkpoints.append({"step": step, "status": "scored", "accuracy_by_category": accuracy_by_category})

    intervals = []
    for earlier_step, later_step in pairwise(steps):
        earlier = checkpoint_outcomes[earlier_step]
        later = checkpoint_outcomes[later_step]
        if earlier is None or later is None:
            continue  # a missing checkpoint breaks the chain: no interval bridges it
        interval = {
            "from_step": earlier_step,
            "to_step": later_step,
            "both_scored": 0,
            "gained": 0,
            "forgotten": 0,
            "stayed_right": 0,
            "stayed_wrong": 0,
            "unscored_in_either": 0,
            "by_category": {category: {"both_scored": 0, "gained": 0, "forgotten": 0} for category in categories},
        }
        for row_id, category in row_categories.items():
            before = earlier.get(row_id)
            after = later.get(row_id)
            if before is None or after is None:
                interval["unscored_in_either"] += 1
                continue
            interval["both_scored"] += 1
            interval["by_category"][category]["both_scored"] += 1
            if not before and after:
                interval["gained"] += 1
                interval["by_category"][category]["gained"] += 1
            elif before and not after:
                interval["forgotten"] += 1
                interval["by_category"][category]["forgotten"] += 1
            elif before:
                interval["stayed_right"] += 1
            else:
                interval["stayed_wrong"] += 1
        intervals.append(interval)

    return {
        "categories": categories,
        "checkpoints": checkpoints,
        "intervals": intervals,
        "missing_checkpoint_steps": missing_steps,
    }

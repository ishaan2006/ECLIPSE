"""O35 per-token learning curves on a frozen development probe [host].

Input: the probe row IDs (the frozen universe) and, per checkpoint step, a mapping row_id -> True | False | None.
A checkpoint given as None is missing: it is reported as a gap, never as zero accuracy. A row absent from a present checkpoint
counts as unscored there. Row IDs outside the frozen probe are rejected, so the probe cannot be replaced silently.
Results are keyed by row ID, so the order in which outcomes arrive does not change the output.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def build_token_learning_curves(
    probe_row_ids: Sequence[str],
    checkpoint_outcomes: Mapping[int, Mapping[str, bool | Mapping[str, object] | None] | None],
    *,
    free_generation_outcomes: Mapping[int, Mapping[str, str] | None] | None = None,
) -> dict:
    probe_ids = list(probe_row_ids)
    if len(set(probe_ids)) != len(probe_ids):
        raise ValueError("probe_row_ids contains duplicates")
    probe_id_set = set(probe_ids)
    for step, outcomes in checkpoint_outcomes.items():
        if isinstance(step, bool) or not isinstance(step, int):
            raise TypeError(f"checkpoint step must be an int, got {step!r}")
        if outcomes is None:
            continue
        unknown_row_ids = sorted(set(outcomes) - probe_id_set)
        if unknown_row_ids:
            raise ValueError(f"checkpoint {step} reports rows outside the frozen probe: {unknown_row_ids}")
        for row_id, value in outcomes.items():
            if value is not None and not isinstance(value, (bool, Mapping)):
                raise ValueError(f"checkpoint {step} row {row_id!r} must be bool, metric mapping, or None")
            if isinstance(value, Mapping):
                if set(value) - {"correct", "gold_margin", "loss"}:
                    raise ValueError(f"checkpoint {step} row {row_id!r} contains unknown metrics")
                if "correct" in value and not isinstance(value["correct"], bool):
                    raise ValueError(f"checkpoint {step} row {row_id!r} correct must be bool")
                for metric in ("gold_margin", "loss"):
                    if metric in value and (isinstance(value[metric], bool) or not isinstance(value[metric], (int, float))):
                        raise ValueError(f"checkpoint {step} row {row_id!r} {metric} must be numeric")

    steps = sorted(checkpoint_outcomes)
    checkpoints = []
    for step in steps:
        outcomes = checkpoint_outcomes[step]
        if outcomes is None:
            checkpoints.append({"step": step, "status": "missing", "scored_rows": 0, "correct_rows": 0, "accuracy": None})
            continue
        scored = [value for value in (outcomes.get(row_id) for row_id in probe_ids) if value is not None]
        correctness = [value if isinstance(value, bool) else value.get("correct") for value in scored]
        correctness = [value for value in correctness if value is not None]
        losses = [float(value["loss"]) for value in scored if isinstance(value, Mapping) and "loss" in value]
        margins = [float(value["gold_margin"]) for value in scored if isinstance(value, Mapping) and "gold_margin" in value]
        correct = sum(1 for value in correctness if value)
        checkpoints.append(
            {
                "step": step,
                "status": "scored",
                "scored_rows": len(scored),
                "correct_rows": correct if correctness else None,
                "accuracy": (correct / len(correctness)) if correctness else None,
                "mean_gold_margin": sum(margins) / len(margins) if margins else None,
                "mean_loss": sum(losses) / len(losses) if losses else None,
            }
        )

    rows = {}
    for row_id in probe_ids:
        trajectory = []
        for step in steps:
            outcomes = checkpoint_outcomes[step]
            trajectory.append(None if outcomes is None else outcomes.get(row_id))
        rows[row_id] = trajectory

    generation = free_generation_outcomes or {}
    if any(isinstance(step, bool) or not isinstance(step, int) for step in generation):
        raise TypeError("free-generation checkpoint steps must be ints")
    if any(not isinstance(prompt, str) or not isinstance(output, str)
           for outputs in generation.values() if outputs is not None for prompt, output in outputs.items()):
        raise ValueError("free-generation records must map prompt IDs to text")
    return {"steps": steps, "checkpoints": checkpoints, "rows": rows,
            "free_generation": {step: dict(outputs) if outputs is not None else None
                                for step, outputs in sorted(generation.items())}}

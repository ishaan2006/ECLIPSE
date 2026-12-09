"""F79 optimizer comparison panel for E040d evidence records [host].

This panel validates and summarizes completed run metadata only. It never starts
an optimizer or claims superiority without matched data, initialization, budget,
and replicated runs. Names such as Muon and M3 require explicit implementations.
"""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations
from typing import Any

REQUIRED_FIELDS = (
    "optimizer", "implementation", "code_revision", "hyperparameters",
    "parameter_groups", "data_fingerprint", "initialization_fingerprint",
    "training_budget", "replicate", "loss_curve", "update_norms", "shifts",
    "quantization_diagnostics",
)


def compare_optimizer_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        raise ValueError("at least one optimizer run is required")
    for index, run in enumerate(runs):
        missing = [field for field in REQUIRED_FIELDS if field not in run]
        if missing:
            raise ValueError(f"run {index} missing fields: {', '.join(missing)}")
        if run["optimizer"] in {"Muon", "M3"} and not run["implementation"]:
            raise ValueError(f"run {index} needs an explicit adapter for {run['optimizer']}")
        if not isinstance(run["parameter_groups"], list):
            raise TypeError(f"run {index} parameter_groups must be a list")
        if not isinstance(run["hyperparameters"], dict):
            raise TypeError(f"run {index} hyperparameters must be a mapping")
        if not run["code_revision"]:
            raise ValueError(f"run {index} needs an exact code_revision")
        for field in ("loss_curve", "update_norms"):
            values = run[field]
            if not isinstance(values, list) or not values:
                raise ValueError(f"run {index} {field} must be a non-empty list")
            if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in values):
                raise TypeError(f"run {index} {field} must contain numbers")
    matched_fields = ("data_fingerprint", "initialization_fingerprint", "training_budget")
    unmatched_fields = [
        "data" if field == "data_fingerprint" else "initialization" if field == "initialization_fingerprint" else "budget"
        for field in matched_fields
        if any(run[field] != runs[0][field] for run in runs)
    ]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        grouped[str(run["optimizer"])].append(run)
    comparisons = []
    optimizer_runs: dict[str, list[dict[str, Any]]] = {}
    for optimizer, group in sorted(grouped.items()):
        optimizer_runs[optimizer] = group
        group_reference = group[0]
        optimizer_matched = all(
            all(run[field] == group_reference[field] for field in matched_fields)
            for run in group
        )
        comparisons.append({
            "optimizer": optimizer,
            "runs": len(group),
            "replicates": sorted(run["replicate"] for run in group),
            "matched_to_all_runs": not unmatched_fields,
            "matched_within_optimizer": optimizer_matched,
            "replicated": len({run["replicate"] for run in group}) >= 2,
            "explicit_implementation": all(bool(run["implementation"]) for run in group),
            "run_details": [
                {field: run[field] for field in REQUIRED_FIELDS}
                for run in sorted(group, key=lambda item: str(item["replicate"]))
            ],
            "excluded_parameter_groups": [
                {"run_replicate": run["replicate"], "groups": [
                    item for item in run["parameter_groups"] if item.get("trainable") is False
                ]} for run in group
            ],
        })
    pair_comparisons = []
    for (left_name, left_runs), (right_name, right_runs) in combinations(sorted(optimizer_runs.items()), 2):
        pair_runs = left_runs + right_runs
        controls_matched = all(
            all(run[field] == pair_runs[0][field] for field in matched_fields)
            for run in pair_runs
        )

        def mean_curve(group: list[dict[str, Any]], field: str) -> list[float] | None:
            lengths = {len(run[field]) for run in group}
            if len(lengths) != 1:
                return None
            curve_length = lengths.pop()
            return [
                math.fsum(float(run[field][step]) for run in group) / len(group)
                for step in range(curve_length)
            ]

        left_loss = mean_curve(left_runs, "loss_curve")
        right_loss = mean_curve(right_runs, "loss_curve")
        left_norms = mean_curve(left_runs, "update_norms")
        right_norms = mean_curve(right_runs, "update_norms")
        loss_delta = None
        if controls_matched and left_loss is not None and right_loss is not None and len(left_loss) == len(right_loss):
            loss_delta = [right - left for left, right in zip(left_loss, right_loss, strict=True)]
        norm_delta = None
        if controls_matched and left_norms is not None and right_norms is not None and len(left_norms) == len(right_norms):
            norm_delta = [right - left for left, right in zip(left_norms, right_norms, strict=True)]
        pair_comparisons.append({
            "optimizers": [left_name, right_name],
            "controls_matched": controls_matched,
            "mean_loss_curves": {left_name: left_loss, right_name: right_loss},
            "right_minus_left_loss_curve": loss_delta,
            "mean_update_norm_curves": {left_name: left_norms, right_name: right_norms},
            "right_minus_left_update_norm_curve": norm_delta,
            "configurations": {
                optimizer: [
                    {
                        "replicate": run["replicate"],
                        "implementation": run["implementation"],
                        "code_revision": run["code_revision"],
                        "hyperparameters": run["hyperparameters"],
                        "parameter_groups": run["parameter_groups"],
                        "shifts": run["shifts"],
                        "quantization_diagnostics": run["quantization_diagnostics"],
                    }
                    for run in optimizer_runs[optimizer]
                ]
                for optimizer in (left_name, right_name)
            },
        })
    return {
        "comparisons": comparisons,
        "optimizer_pair_comparisons": pair_comparisons,
        "unmatched_fields": unmatched_fields,
        "may_claim_optimizer_superiority": bool(runs) and all(
            item["matched_to_all_runs"] and item["matched_within_optimizer"]
            and item["replicated"] and item["explicit_implementation"]
            for item in comparisons
        ),
        "measurement_label": "[host]",
    }

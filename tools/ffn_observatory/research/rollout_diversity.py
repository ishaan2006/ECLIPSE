"""F78 rollout diversity meter: distinct raw and normalised expressions per prompt [host].

Input: the same JSON Lines rollout format as the F76 viewer (see rollout_view.py).
Normalised expression: all whitespace removed. Raw expression: the string exactly as sampled.

Usage:
    PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.research.rollout_diversity rollouts.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from tools.ffn_observatory.research.rollout_view import load_rollout_records, validate_rollout_record


def normalize_expression(expression: str) -> str:
    """Remove every whitespace character; digits and operators are left as they are."""
    return "".join(expression.split())


def measure_rollout_diversity(records: list[dict]) -> list[dict]:
    """One row per prompt, sorted by prompt_id: rollout count and distinct raw and normalised expressions."""
    raw_expressions_per_prompt: dict[str, set[str]] = defaultdict(set)
    normalized_expressions_per_prompt: dict[str, set[str]] = defaultdict(set)
    rollouts_per_prompt: dict[str, int] = defaultdict(int)
    for record in records:
        validate_rollout_record(record, "rollout record")
        prompt_id = record["prompt_id"]
        rollouts_per_prompt[prompt_id] += 1
        raw_expressions_per_prompt[prompt_id].add(record["student_expression"])
        normalized_expressions_per_prompt[prompt_id].add(normalize_expression(record["student_expression"]))
        # Keep malformed or invalid samples in the denominator; an optional
        # validator result is visibility metadata, not a filter.
    return [
        {
            "prompt_id": prompt_id,
            "rollouts": rollouts_per_prompt[prompt_id],
            "distinct_raw_expressions": len(raw_expressions_per_prompt[prompt_id]),
            "distinct_normalized_expressions": len(normalized_expressions_per_prompt[prompt_id]),
            "validity_labels": [
                item.get("validity", "unspecified") for item in records if item["prompt_id"] == prompt_id
            ],
            "validity_counts": dict(sorted(Counter(
                item.get("validity", "unspecified") for item in records if item["prompt_id"] == prompt_id
            ).items())),
            "sample_count_includes_invalid": True,
            "metadata": {
                "random_expert_settings": sorted({
                    str(item["random_expert_setting"]) for item in records
                    if item["prompt_id"] == prompt_id and "random_expert_setting" in item
                }),
                "decoding_modes": sorted({
                    str(item["decoding_mode"]) for item in records
                    if item["prompt_id"] == prompt_id and "decoding_mode" in item
                }),
                "router_interventions": sorted({
                    str(item["router_intervention"]) for item in records
                    if item["prompt_id"] == prompt_id and "router_intervention" in item
                }),
            },
            # Keep the original flat fields for existing saved-report consumers.
            "random_expert_settings": sorted({
                str(item["random_expert_setting"]) for item in records
                if item["prompt_id"] == prompt_id and "random_expert_setting" in item
            }),
            "decoding_modes": sorted({
                str(item["decoding_mode"]) for item in records
                if item["prompt_id"] == prompt_id and "decoding_mode" in item
            }),
        }
        for prompt_id in sorted(rollouts_per_prompt)
    ]


def present_diversity_as_accuracy(rows: list[dict]) -> None:
    """Accuracy is a correctness metric; diversity cannot be relabeled as one."""
    raise ValueError("rollout diversity is not accuracy; score outputs against gold with a declared evaluator")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Count distinct rollout expressions per prompt (F78).")
    parser.add_argument("rollouts", type=Path, help="JSON Lines file of saved rollouts")
    arguments = parser.parse_args(argv)
    rows = measure_rollout_diversity(load_rollout_records(arguments.rollouts))
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

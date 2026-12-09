"""F77 on/off-policy mix meter: measures the on-policy share of each training batch [host].

Input: JSON Lines, one row per training example with the fields
    batch_index (int), row_source ("on_policy" or "off_policy").

Usage:
    PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.research.mix_meter batch_rows.jsonl --target-lambda 0.3

The meter only counts labels written by the training run; it does not choose rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from train.e040c_gkd import OFF_POLICY_SOURCE, ON_POLICY_SOURCE

KNOWN_ROW_SOURCES = (ON_POLICY_SOURCE, OFF_POLICY_SOURCE)


def measure_on_policy_fraction(batch_rows: list[dict], target_lambda_on_policy: float) -> dict:
    """Per-batch and overall on-policy fractions; also whether every batch hits the target exactly."""
    if not 0.0 <= target_lambda_on_policy <= 1.0:
        raise ValueError(f"target_lambda_on_policy must be in [0, 1], got {target_lambda_on_policy}")
    rows_per_batch: Counter = Counter()
    on_policy_rows_per_batch: Counter = Counter()
    for row in batch_rows:
        batch_index = row.get("batch_index")
        row_source = row.get("row_source")
        if not isinstance(batch_index, int):
            raise TypeError(f"batch_index must be an int, got {batch_index!r}")
        if row_source not in KNOWN_ROW_SOURCES:
            raise ValueError(f"row_source must be one of {KNOWN_ROW_SOURCES}, got {row_source!r}")
        if isinstance(row.get("loss_token_count"), int) and row["loss_token_count"] < 0:
            raise ValueError("loss_token_count must be non-negative")
        rows_per_batch[batch_index] += 1
        if row_source == ON_POLICY_SOURCE:
            on_policy_rows_per_batch[batch_index] += 1
    per_batch_fraction = {
        batch_index: on_policy_rows_per_batch[batch_index] / rows_per_batch[batch_index]
        for batch_index in sorted(rows_per_batch)
    }
    total_rows = sum(rows_per_batch.values())
    overall_on_policy_rows = sum(on_policy_rows_per_batch.values())
    rows_with_token_counts = all(isinstance(row.get("loss_token_count"), int) for row in batch_rows)
    on_policy_loss_tokens = sum(
        row["loss_token_count"] for row in batch_rows if row["row_source"] == ON_POLICY_SOURCE
    ) if rows_with_token_counts else None
    total_loss_tokens = sum(row["loss_token_count"] for row in batch_rows) if rows_with_token_counts else None
    return {
        "target_lambda_on_policy": target_lambda_on_policy,
        "per_batch_on_policy_fraction": per_batch_fraction,
        "overall_on_policy_fraction": overall_on_policy_rows / total_rows if total_rows else 0.0,
        "overall_on_policy_rows": overall_on_policy_rows,
        "total_rows": total_rows,
        "every_batch_matches_target": all(
            abs(fraction - target_lambda_on_policy) < 1e-9 for fraction in per_batch_fraction.values()
        ),
        "ratio_basis": "rows",
        "per_batch_token_fraction": None,
        "overall_on_policy_loss_token_fraction": (
            on_policy_loss_tokens / total_loss_tokens if total_loss_tokens else 0.0
        ) if rows_with_token_counts else None,
        "on_policy_loss_tokens": on_policy_loss_tokens,
        "total_loss_tokens": total_loss_tokens,
        "padding_tokens_excluded": True,
        "runtime_injection_tokens_excluded": True,
        "ignored_loss_tokens_excluded": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure the on-policy fraction of training batches (F77).")
    parser.add_argument("batch_rows", type=Path, help="JSON Lines file with batch_index and row_source")
    parser.add_argument("--target-lambda", type=float, required=True, help="intended on-policy ratio, e.g. 0.3")
    arguments = parser.parse_args(argv)
    batch_rows = [
        json.loads(line)
        for line in arguments.batch_rows.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = measure_on_policy_fraction(batch_rows, arguments.target_lambda)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""F76 on-policy rollout viewer: reads saved rollouts and prints each with its reward [host].

Input: JSON Lines, one rollout per line with the fields
    prompt_id (str), rollout_index (int), student_expression (str), gold_expression (str).

Usage:
    PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.research.rollout_view rollouts.jsonl [--limit 20]

The reward is train.e040c_reward.edit_distance_reward. Nothing is re-sampled: this only reads saved rollouts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from train.e040c_reward import edit_distance_reward

REQUIRED_ROLLOUT_FIELDS = {
    "prompt_id": str,
    "rollout_index": int,
    "student_expression": str,
    "gold_expression": str,
}
OPTIONAL_ROLLOUT_FIELDS = {
    "student_token_ids": list,
    "context_id": str,
    "context_origin": str,
    "student_scores": list,
    "teacher_scores": list,
    "reverse_kl": (int, float),
    "kl_estimator": str,
    "validity": str,
    "decoding_mode": str,
    "random_expert_setting": (str, int, float, bool),
}


def validate_rollout_record(record: object, source_description: str) -> dict:
    """Return the record if valid; a missing field raises ValueError, a wrong type raises TypeError."""
    if not isinstance(record, dict):
        raise TypeError(f"{source_description}: rollout record must be a JSON object")
    for field_name, expected_type in REQUIRED_ROLLOUT_FIELDS.items():
        if field_name not in record:
            raise ValueError(f"{source_description}: rollout record is missing field '{field_name}'")
        if not isinstance(record[field_name], expected_type):
            raise TypeError(
                f"{source_description}: field '{field_name}' must be {expected_type.__name__}, "
                f"got {record[field_name]!r}"
            )
    for field_name, expected_type in OPTIONAL_ROLLOUT_FIELDS.items():
        if field_name in record and not isinstance(record[field_name], expected_type):
            raise TypeError(f"{source_description}: field '{field_name}' has invalid type")
    if (
        "student_scores" in record
        and "teacher_scores" in record
        and len(record["student_scores"]) != len(record["teacher_scores"])
    ):
        raise ValueError(f"{source_description}: student and teacher scores must share positions")
    if "reverse_kl" in record and record.get("kl_estimator") == "sampled_log_ratio":
        record = {**record, "kl_is_exact_full_vocabulary": False}
    return record


def load_rollout_records(path: Path | str) -> list[dict]:
    """Read and validate every rollout in a JSON Lines file (blank lines are skipped)."""
    rollouts_path = Path(path)
    records: list[dict] = []
    for line_number, line in enumerate(rollouts_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        records.append(validate_rollout_record(record, f"{rollouts_path}:{line_number}"))
    return records


def render_rollout_lines(records: list[dict]) -> list[str]:
    """One line per rollout: prompt, rollout index, reward to 3 decimals, student and gold expressions."""
    lines = []
    for record in records:
        reward = edit_distance_reward(record["student_expression"], record["gold_expression"])
        lines.append(
            f"{record['prompt_id']} #{record['rollout_index']} reward {reward:.3f} "
            f"student={record['student_expression']!r} gold={record['gold_expression']!r}"
            + (f" context={record['context_id']!r}/{record['context_origin']}" if "context_id" in record else "")
            + (f" reverse_kl={record['reverse_kl']:.6f} estimator={record.get('kl_estimator', 'unspecified')}" if "reverse_kl" in record else "")
            + (" exact_full_vocab_kl=false" if record.get("kl_is_exact_full_vocabulary") is False else "")
            + " [host]"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print saved on-policy rollouts with their rewards (F76).")
    parser.add_argument("rollouts", type=Path, help="JSON Lines file of saved rollouts")
    parser.add_argument("--limit", type=int, default=None, help="show at most this many rollouts")
    arguments = parser.parse_args(argv)
    records = load_rollout_records(arguments.rollouts)
    if arguments.limit is not None:
        records = records[: arguments.limit]
    for line in render_rollout_lines(records):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())

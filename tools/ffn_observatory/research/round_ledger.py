"""F84 dream round ledger: one append-only JSON line per dream round [host].

Each round records every candidate row with its bucket, its source and its verdict, the bucket composition of the
accepted rows, the bucket counts before and after the round, and the replay quota.

Row source. Every row is either "replay" (drawn from the current training mix) or "failure_bucket" (a dream row aimed
at a failing bucket). A failure_bucket row must name one of the round's declared failure buckets.

Replay quota (docs/STAGE3_RESEARCH_PLAN.md, step 3 "data": 30% failure-bucket rows, 70% replay of the current mix).
Over the ACCEPTED rows of a round (the rows that would be trained on), replay rows must be at least 70% by row
occurrence. In integers: required_replay_row_count = ceil(70 * n / 100), and the round passes when
replay_row_count >= required_replay_row_count. Equivalently, failure_bucket rows are at most n minus that.
Duplicate rows count once per occurrence.

A round that violates the quota is written to the ledger with status "rejected_replay_quota" so the attempt is kept
on record, and then ReplayQuotaViolation is raised. A rejected round must not be used for training. The stop advisor
ignores rejected rounds. Round ids must be unique in the ledger, whatever their status.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

REPLAY_QUOTA_MINIMUM_PERCENT = 70
ROUND_STATUS_ACCEPTED = "accepted"
ROUND_STATUS_REJECTED_REPLAY_QUOTA = "rejected_replay_quota"
SOURCE_REPLAY = "replay"
SOURCE_FAILURE_BUCKET = "failure_bucket"
_SOURCES = (SOURCE_REPLAY, SOURCE_FAILURE_BUCKET)
_VERDICTS = ("accepted", "rejected")
_LEDGER_FORMAT_VERSION = 2


class ReplayQuotaViolation(ValueError):
    """The round's replay rows are below the replay quota. The round was recorded as rejected."""


class RoundGateViolation(ValueError):
    """A failed round gate was recorded; the round must not be used for training."""


def _validated_bucket_counts(bucket_counts: Mapping[str, int], label: str) -> dict[str, int]:
    if not bucket_counts:
        raise ValueError(f"{label} must name at least one bucket")
    validated: dict[str, int] = {}
    for bucket_name, count in bucket_counts.items():
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"{label}[{bucket_name!r}] must be a non-negative integer, got {count!r}")
        validated[str(bucket_name)] = count
    return dict(sorted(validated.items()))


def _validated_row_verdicts(
    row_verdicts: Sequence[Mapping[str, object]], failure_bucket_set: set[str]
) -> list[dict[str, object]]:
    if not row_verdicts:
        raise ValueError("a dream round needs at least one candidate row")
    seen_row_ids: set[str] = set()
    validated: list[dict[str, str]] = []
    for row in row_verdicts:
        row_id = row.get("row_id", "")
        bucket = row.get("bucket", "")
        source = row.get("source", "")
        verdict = row.get("verdict", "")
        if not row_id or row_id in seen_row_ids:
            raise ValueError(f"row_id must be non-empty and unique within the round, got {row_id!r}")
        if verdict not in _VERDICTS:
            raise ValueError(f"row {row_id!r} has verdict {verdict!r}; expected one of {_VERDICTS}")
        if source not in _SOURCES:
            raise ValueError(f"row {row_id!r} has source {source!r}; expected one of {_SOURCES}")
        if not bucket:
            raise ValueError(f"row {row_id!r} has no bucket")
        if source == SOURCE_FAILURE_BUCKET and bucket not in failure_bucket_set:
            raise ValueError(f"row {row_id!r} is a failure_bucket row in bucket {bucket!r}, which is not declared")
        seen_row_ids.add(row_id)
        validated_row: dict[str, object] = {
                "row_id": row_id,
                "bucket": bucket,
                "source": source,
                "verdict": verdict,
                "reason": str(row.get("reason", "")),
            }
        if "token_count" in row:
            token_count = row["token_count"]
            if not isinstance(token_count, int) or isinstance(token_count, bool) or token_count < 0:
                raise ValueError(f"row {row_id!r} token_count must be a non-negative integer, got {token_count!r}")
            validated_row["token_count"] = token_count
        validated.append(validated_row)
    return validated


def _json_object(value: Mapping | None, label: str) -> dict | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping or None")
    result = dict(value)
    try:
        json.dumps(result, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must contain finite JSON-compatible values") from error
    return result


def read_dream_rounds(ledger_path: Path) -> list[dict]:
    path = Path(ledger_path)
    if not path.is_file():
        return []
    rounds: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rounds.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number} is not valid JSON") from error
    return rounds


def append_dream_round(
    ledger_path: Path,
    round_id: str,
    failure_buckets: Sequence[str],
    row_verdicts: Sequence[Mapping[str, object]],
    bucket_counts_before: Mapping[str, int],
    bucket_counts_after: Mapping[str, int],
    *,
    input_incumbent: str | None = None,
    training_settings: Mapping | None = None,
    gate_results: Mapping[str, bool] | None = None,
) -> dict:
    if not round_id:
        raise ValueError("round_id must be non-empty")
    if not failure_buckets:
        raise ValueError("a dream round must declare at least one failure bucket")
    failure_bucket_set = {str(bucket) for bucket in failure_buckets}
    validated_rows = _validated_row_verdicts(row_verdicts, failure_bucket_set)
    counts_before = _validated_bucket_counts(bucket_counts_before, "bucket_counts_before")
    counts_after = _validated_bucket_counts(bucket_counts_after, "bucket_counts_after")
    settings_record = _json_object(training_settings, "training_settings")
    gates_record = _json_object(gate_results, "gate_results")
    if gates_record is not None and any(not isinstance(value, bool) for value in gates_record.values()):
        raise ValueError("gate_results values must be booleans")
    if input_incumbent is not None and (not isinstance(input_incumbent, str) or not input_incumbent.strip()):
        raise ValueError("input_incumbent must be a non-empty identifier or None")

    path = Path(ledger_path)
    if any(existing.get("round_id") == round_id for existing in read_dream_rounds(path)):
        raise ValueError(f"round_id {round_id!r} already exists in the ledger")

    accepted_rows = [row for row in validated_rows if row["verdict"] == "accepted"]
    if not accepted_rows:
        raise ValueError("a dream round needs at least one accepted row")
    composition: dict[str, int] = {}
    for row in accepted_rows:
        composition[row["bucket"]] = composition.get(row["bucket"], 0) + 1
    total_accepted_row_count = len(accepted_rows)
    replay_row_count = sum(1 for row in accepted_rows if row["source"] == SOURCE_REPLAY)
    failure_bucket_row_count = total_accepted_row_count - replay_row_count
    required_replay_row_count = -(-REPLAY_QUOTA_MINIMUM_PERCENT * total_accepted_row_count // 100)
    quota_passed = replay_row_count >= required_replay_row_count
    token_counts_present = all("token_count" in row for row in accepted_rows)
    total_accepted_token_count = (
        sum(int(row["token_count"]) for row in accepted_rows) if token_counts_present else None
    )
    replay_token_count = (
        sum(int(row["token_count"]) for row in accepted_rows if row["source"] == SOURCE_REPLAY)
        if token_counts_present
        else None
    )
    failure_bucket_token_count = (
        total_accepted_token_count - replay_token_count if token_counts_present else None
    )
    gates_passed = gates_record is None or all(gates_record.values())
    status = ROUND_STATUS_ACCEPTED
    if not quota_passed:
        status = ROUND_STATUS_REJECTED_REPLAY_QUOTA
    elif not gates_passed:
        status = "rejected_gate"

    record = {
        "format_version": _LEDGER_FORMAT_VERSION,
        "round_id": round_id,
        "status": status,
        "input_incumbent": input_incumbent,
        "generated_row_count": len(validated_rows),
        "training_settings": settings_record,
        "gate_results": gates_record,
        "gate_results_passed": gates_passed if gates_record is not None else None,
        "failure_buckets": sorted(failure_bucket_set),
        "accepted_row_count": total_accepted_row_count,
        "rejected_row_count": len(validated_rows) - total_accepted_row_count,
        "bucket_composition_of_accepted_rows": dict(sorted(composition.items())),
        "replay_quota": {
            "minimum_replay_percent": REPLAY_QUOTA_MINIMUM_PERCENT,
            "replay_row_count": replay_row_count,
            "failure_bucket_row_count": failure_bucket_row_count,
            "total_accepted_row_count": total_accepted_row_count,
            "required_replay_row_count": required_replay_row_count,
            "passed": quota_passed,
            "replay_token_count": replay_token_count,
            "failure_bucket_token_count": failure_bucket_token_count,
            "total_accepted_token_count": total_accepted_token_count,
            "replay_token_fraction": (
                replay_token_count / total_accepted_token_count
                if total_accepted_token_count not in (None, 0)
                else None
            ),
            "failure_bucket_token_fraction": (
                failure_bucket_token_count / total_accepted_token_count
                if total_accepted_token_count not in (None, 0)
                else None
            ),
        },
        "bucket_counts_before": counts_before,
        "bucket_counts_after": counts_after,
        "row_verdicts": validated_rows,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")

    if not quota_passed:
        raise ReplayQuotaViolation(
            f"round {round_id!r} violates the replay quota: {replay_row_count} replay rows of "
            f"{total_accepted_row_count} accepted rows, needs at least {required_replay_row_count} "
            f"({REPLAY_QUOTA_MINIMUM_PERCENT}%, rounded up). Recorded as {ROUND_STATUS_REJECTED_REPLAY_QUOTA}."
        )
    if not gates_passed:
        raise RoundGateViolation(f"round {round_id!r} has one or more failed gates; recorded as rejected_gate")
    return record

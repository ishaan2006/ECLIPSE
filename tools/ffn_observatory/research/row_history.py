"""F118 per-row history ledger: right, wrong or unscored per (row, decode mode, checkpoint). [host]

Read-only. Input is JSONL, one object per line:
  {"row_id": str, "checkpoint_id": str, "decode_mode": str, "verdict": "right"|"wrong"|"unscored", "margin": number|null}

- "unscored" (the row was not scored at that checkpoint) is a verdict of its own. It is never counted as "wrong".
- margin is a finite number for "right" and "wrong"; it must be null for "unscored".
- A (row_id, decode_mode, checkpoint_id) key written twice is a duplicate write. The ledger refuses to build
  from duplicates rather than guessing which write is right.
- The ledger's identity does not depend on input order: it is keyed by (row_id, decode_mode), holds checkpoints in
  sorted order, and has a canonical JSON form. Reordered input gives the same ledger.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tools.ffn_observatory.research.split_access import (
    SplitAccessDenied,
    SplitPolicy,
    _log,
    read_split_rows,
)

VERDICT_RIGHT = "right"
VERDICT_WRONG = "wrong"
VERDICT_UNSCORED = "unscored"
VERDICTS = (VERDICT_RIGHT, VERDICT_WRONG, VERDICT_UNSCORED)


def _validate_record(record: dict[str, Any], line_number: int) -> dict[str, Any]:
    for key in ("row_id", "checkpoint_id", "decode_mode"):
        if not isinstance(record.get(key), str) or not record[key]:
            raise ValueError(f"line {line_number}: {key} must be a non-empty string, got {record.get(key)!r}")
    verdict = record.get("verdict")
    if verdict not in VERDICTS:
        raise ValueError(f"line {line_number}: verdict must be one of {VERDICTS}, got {verdict!r}")
    margin = record.get("margin")
    if verdict == VERDICT_UNSCORED:
        if margin is not None:
            raise ValueError(f"line {line_number}: margin must be null for an unscored row, got {margin!r}")
    else:
        is_number = isinstance(margin, (int, float)) and not isinstance(margin, bool)
        if not is_number or not math.isfinite(float(margin)):
            raise ValueError(f"line {line_number}: margin must be a finite number for {verdict!r}, got {margin!r}")
    validated: dict[str, Any] = {
        "row_id": record["row_id"],
        "checkpoint_id": record["checkpoint_id"],
        "decode_mode": record["decode_mode"],
        "verdict": verdict,
        "margin": None if margin is None else float(margin),
    }
    for opt in ("dataset_version", "evaluator_version", "output_reference", "split"):
        if opt in record and record[opt] is not None:
            if not isinstance(record[opt], str):
                raise ValueError(f"line {line_number}: {opt} must be a string, got {record[opt]!r}")
            validated[opt] = record[opt]
    if "seed" in record and record["seed"] is not None:
        if isinstance(record["seed"], bool) or not isinstance(record["seed"], (int, str)):
            raise ValueError(f"line {line_number}: seed must be an int or string, got {record['seed']!r}")
        validated["seed"] = record["seed"]
    return validated


def parse_row_history_jsonl(lines: Iterable[str]) -> list[dict[str, Any]]:
    """Parse and validate JSONL lines. Blank lines are skipped. Raises ValueError with the line number."""
    records = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"line {line_number}: not valid JSON ({error})") from error
        if not isinstance(record, dict):
            raise TypeError(f"line {line_number}: expected a JSON object")
        records.append(_validate_record(record, line_number))
    return records


def find_duplicate_writes(records: Iterable[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """Sorted (row_id, checkpoint_id, decode_mode) keys that are written more than once."""
    counts = Counter((record["row_id"], record["checkpoint_id"], record["decode_mode"]) for record in records)
    return sorted(key for key, count in counts.items() if count > 1)


def build_row_history_ledger(records: Iterable[dict[str, Any]]) -> dict[tuple[str, str], dict[str, str]]:
    """Ledger keyed by (row_id, decode_mode) -> {checkpoint_id: verdict}. Refuses duplicate writes."""
    records = list(records)
    duplicates = find_duplicate_writes(records)
    if duplicates:
        raise ValueError(f"duplicate writes for {len(duplicates)} key(s), first: {duplicates[0]}")
    ledger: dict[tuple[str, str], dict[str, str]] = {}
    for record in records:
        row_key = (record["row_id"], record["decode_mode"])
        ledger.setdefault(row_key, {})[record["checkpoint_id"]] = record["verdict"]
    return {
        row_key: dict(sorted(checkpoint_verdicts.items())) for row_key, checkpoint_verdicts in sorted(ledger.items())
    }


def count_verdicts(ledger: dict[tuple[str, str], dict[str, str]]) -> dict[str, int]:
    """Counts of each verdict over all (row, decode mode, checkpoint) cells. All three verdicts are always present."""
    counts = Counter(verdict for checkpoint_verdicts in ledger.values() for verdict in checkpoint_verdicts.values())
    return {verdict: counts.get(verdict, 0) for verdict in VERDICTS}


def ledger_to_canonical_json(ledger: dict[tuple[str, str], dict[str, str]]) -> str:
    """Deterministic JSON text for a ledger, sorted by row and decode mode."""
    entries = [
        {"row_id": row_id, "decode_mode": decode_mode, "checkpoints": checkpoint_verdicts}
        for (row_id, decode_mode), checkpoint_verdicts in sorted(ledger.items())
    ]
    return json.dumps(entries, sort_keys=True, separators=(",", ":"))


def compute_ledger_fingerprint(ledger: dict[tuple[str, str], dict[str, str]]) -> str:
    """Stable SHA-256 fingerprint of the canonical ledger JSON."""
    return hashlib.sha256(ledger_to_canonical_json(ledger).encode("utf-8")).hexdigest()


def load_row_history_file(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate row history records from a file. Identity is independent of file path or name."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        return parse_row_history_jsonl(handle)


def join_row_history_with_split(
    records: Iterable[dict[str, Any]],
    split: str,
    *,
    principal: str,
    purpose: str,
    registry: dict,
    log_path: Path,
    policy: SplitPolicy | None = None,
    candidate_id: str | None = None,
    split_hash: str | None = None,
    join_key: str = "row_id",
) -> list[dict[str, Any]]:
    """Join per-row history records with split data, governed by the split access guard.

    If the split is protected (e.g. probe or final_eval) and the principal is unauthorized,
    the split guard denies access and raises SplitAccessDenied before exposing any rows.
    """
    split_rows = read_split_rows(
        split,
        principal=principal,
        purpose=purpose,
        registry=registry,
        log_path=Path(log_path),
        policy=policy,
        candidate_id=candidate_id,
        split_hash=split_hash,
        output_scope="indirect_join",
    )
    split_by_id = {row[join_key]: row for row in split_rows if join_key in row}
    joined = []
    for record in records:
        r_id = record.get(join_key)
        if r_id in split_by_id:
            combined = dict(record)
            combined["split_data"] = split_by_id[r_id]
            joined.append(combined)
    return joined


def guard_row_join(
    records: Iterable[dict[str, Any]],
    *,
    principal: str,
    purpose: str,
    log_path: Path,
    policy: SplitPolicy | None = None,
) -> None:
    """Enforce split access policy when joining or exposing rows that may belong to protected splits."""
    active_policy = policy or SplitPolicy.default()
    for record in records:
        split = record.get("split")
        if split in ("probe", "final_eval") and principal not in active_policy.principals_for(split):
            _log(
                Path(log_path),
                principal=principal,
                purpose=purpose,
                split=split,
                decision="denied",
                reason=f"unauthorized join: principal {principal!r} cannot access rows from protected split {split!r}",
                candidate_id=record.get("checkpoint_id"),
                split_hash=None,
                output_scope="indirect_join",
            )
            raise SplitAccessDenied(f"unauthorized join cannot expose rows from protected split {split!r}")

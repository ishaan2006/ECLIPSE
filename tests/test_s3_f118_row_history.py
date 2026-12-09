from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tools.ffn_observatory.research.row_history import (
    build_row_history_ledger,
    compute_ledger_fingerprint,
    count_verdicts,
    guard_row_join,
    join_row_history_with_split,
    ledger_to_canonical_json,
    load_row_history_file,
    parse_row_history_jsonl,
)
from tools.ffn_observatory.research.split_access import SplitAccessDenied


def test_f118_preserves_unscored_and_canonical_row_identity() -> None:
    records = [
        {"row_id": "sel000", "checkpoint_id": "a", "decode_mode": "shipped", "verdict": "right", "margin": 1.0},
        {"row_id": "sel000", "checkpoint_id": "b", "decode_mode": "shipped", "verdict": "unscored", "margin": None},
    ]
    ledger = build_row_history_ledger(parse_row_history_jsonl([json.dumps(row) for row in records]))
    assert ledger[("sel000", "shipped")] == {"a": "right", "b": "unscored"}


def test_f118_renamed_files_cannot_break_identity(tmp_path: Path) -> None:
    """R118 Gate: renamed files cannot break row/ledger identity."""
    records = [
        {"row_id": "row_beta", "checkpoint_id": "cp_02", "decode_mode": "shipped", "verdict": "right", "margin": 0.5},
        {"row_id": "row_alpha", "checkpoint_id": "cp_01", "decode_mode": "shipped", "verdict": "wrong", "margin": -0.2},
        {"row_id": "row_alpha", "checkpoint_id": "cp_02", "decode_mode": "shipped", "verdict": "unscored", "margin": None},
    ]
    lines = [json.dumps(r) + "\n" for r in records]

    path_original = tmp_path / "original_run_history.jsonl"
    path_renamed = tmp_path / "renamed_archive_v2_history.jsonl"

    path_original.write_text("".join(lines), encoding="utf-8")
    path_renamed.write_text("".join(lines), encoding="utf-8")

    loaded_orig = load_row_history_file(path_original)
    loaded_renamed = load_row_history_file(path_renamed)

    ledger_orig = build_row_history_ledger(loaded_orig)
    ledger_renamed = build_row_history_ledger(loaded_renamed)

    # Content and canonical representations are strictly equal regardless of file path
    assert ledger_orig == ledger_renamed
    assert ledger_to_canonical_json(ledger_orig) == ledger_to_canonical_json(ledger_renamed)
    assert compute_ledger_fingerprint(ledger_orig) == compute_ledger_fingerprint(ledger_renamed)


def test_f118_unscored_is_kept_distinct_from_wrong_and_zero_margin() -> None:
    """Null-versus-zero check: unscored (margin None) != wrong with 0.0 margin."""
    lines = [
        json.dumps({"row_id": "r1", "checkpoint_id": "cp1", "decode_mode": "shipped", "verdict": "unscored", "margin": None}),
        json.dumps({"row_id": "r2", "checkpoint_id": "cp1", "decode_mode": "shipped", "verdict": "wrong", "margin": 0.0}),
        json.dumps({"row_id": "r3", "checkpoint_id": "cp1", "decode_mode": "shipped", "verdict": "right", "margin": 0.0}),
    ]
    records = parse_row_history_jsonl(lines)
    ledger = build_row_history_ledger(records)

    assert ledger[("r1", "shipped")]["cp1"] == "unscored"
    assert ledger[("r2", "shipped")]["cp1"] == "wrong"
    assert ledger[("r3", "shipped")]["cp1"] == "right"

    counts = count_verdicts(ledger)
    assert counts == {"right": 1, "wrong": 1, "unscored": 1}

    # An unscored verdict with numeric margin is invalid
    with pytest.raises(ValueError, match="margin must be null for an unscored row"):
        parse_row_history_jsonl([json.dumps({"row_id": "r1", "checkpoint_id": "cp1", "decode_mode": "shipped", "verdict": "unscored", "margin": 0.0})])


def test_f118_unauthorized_joins_cannot_expose_protected_rows(tmp_path: Path) -> None:
    """R118 Gate: unauthorized joins cannot expose protected rows."""
    probe_marker = "SECRET_PROBE_ROW_DATA_999"
    probe_path = tmp_path / "synthetic_probe.jsonl"
    probe_path.write_text(
        json.dumps({"row_id": "r1", "text": probe_marker, "label": "protected"}) + "\n",
        encoding="utf-8",
    )
    probe_hash = hashlib.sha256(probe_path.read_bytes()).hexdigest()
    registry = {
        "probe": {"path": probe_path, "status": "frozen", "sha256": probe_hash},
    }
    log_file = tmp_path / "access.log"

    history_records = [
        {"row_id": "r1", "checkpoint_id": "cp1", "decode_mode": "shipped", "verdict": "right", "margin": 1.0},
    ]

    # Unauthorized principal 'selection_search' attempted join
    with pytest.raises(SplitAccessDenied):
        join_row_history_with_split(
            history_records,
            split="probe",
            principal="selection_search",
            purpose="tune on probe rows",
            registry=registry,
            log_path=log_file,
        )

    # Probe row content must NOT appear in log
    log_text = log_file.read_text(encoding="utf-8")
    assert probe_marker not in log_text
    assert '"decision": "denied"' in log_text

    # Authorized monitor join succeeds
    joined = join_row_history_with_split(
        history_records,
        split="probe",
        principal="monitor",
        purpose="monitor join",
        registry=registry,
        log_path=log_file,
        candidate_id="cand_test",
        split_hash=probe_hash,
    )
    assert len(joined) == 1
    assert joined[0]["split_data"]["text"] == probe_marker


def test_f118_guard_row_join_denies_unauthorized_access_to_protected_splits(tmp_path: Path) -> None:
    log_file = tmp_path / "join_guard.log"
    protected_records = [
        {"row_id": "r1", "checkpoint_id": "cp1", "decode_mode": "shipped", "verdict": "right", "margin": 1.0, "split": "probe"},
    ]

    # Unauthorized principal
    with pytest.raises(SplitAccessDenied, match="unauthorized join"):
        guard_row_join(protected_records, principal="selection_search", purpose="join", log_path=log_file)

    # Authorized principal passes
    guard_row_join(protected_records, principal="monitor", purpose="monitor join", log_path=log_file)

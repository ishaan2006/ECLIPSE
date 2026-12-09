"""Comprehensive tests for R52 split-access guard across all routes.

Routes tested:
1. CLI: python -m tools.ffn_observatory.research.split_access read/count & tools.ffn_observatory export
2. API: local HTTP server endpoints (/api/runs/<id>)
3. Export: export_csv in tools/ffn_observatory/export.py
4. Viewer data: bank details and neuron export endpoints in server/app.py
5. Bundle: create_bundle in tools/ffn_observatory/bundle.py
6. Indirect joins: join_row_history_with_split in tools/ffn_observatory/research/row_history.py
7. Retries: repeated unauthorized attempts after initial denial
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from tools.ffn_observatory.__main__ import main as cli_main
from tools.ffn_observatory.bundle import create_bundle
from tools.ffn_observatory.export import export_csv
from tools.ffn_observatory.research.row_history import (
    guard_row_join,
    join_row_history_with_split,
)
from tools.ffn_observatory.research.split_access import (
    SplitAccessDenied,
    read_split_rows,
)
from tools.ffn_observatory.research.split_access import (
    main as split_access_cli_main,
)
from tools.ffn_observatory.server import create_server
from tools.ffn_observatory.storage import (
    DATABASE_FILE_NAME,
    MANIFEST_FILE_NAME,
    SCHEMA_VERSION,
)

PROBE_MARKER = "SYNTHETIC_PROBE_SECRET_ROW_XYZ"


def _build_synthetic_run(run_dir: Path, *, scope: str = "probe", protected: bool = True) -> dict:
    """Create a minimal synthetic SQLite run directory with manifest."""
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": run_dir.name,
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "result_label": "[host]",
        "scope": scope,
        "split": scope,
        "protected": protected,
        "model_fingerprint": "synthetic-model-fp",
        "created_at_utc": "2026-11-13T12:00:00Z",
        "finished_at_utc": "2026-11-13T12:01:00Z",
        "provenance": {
            "model_fingerprint": "synthetic-model-fp",
            "config_sha256": "0" * 64,
            "checkpoint_sha256": "1" * 64,
        },
    }
    (run_dir / MANIFEST_FILE_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    db_path = run_dir / DATABASE_FILE_NAME
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE runs (run_id TEXT PRIMARY KEY, schema_version INTEGER NOT NULL, "
            "status TEXT NOT NULL, last_committed_batch INTEGER, epsilon REAL NOT NULL, metadata_json TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
            (run_dir.name, SCHEMA_VERSION, "completed", 1, 0.0, json.dumps({"notes": "synthetic test run"})),
        )
        conn.execute(
            "CREATE TABLE committed_batches (batch_ordinal INTEGER PRIMARY KEY, batch_payload_sha256 TEXT)"
        )
        conn.execute("INSERT INTO committed_batches VALUES (0, 'batch_hash_0')")
        conn.execute(
            "CREATE TABLE layer_stats (layer_index INTEGER PRIMARY KEY, opportunities INTEGER)"
        )
        conn.execute("INSERT INTO layer_stats VALUES (0, 100)")
        conn.execute(
            "CREATE TABLE banks (bank_identifier TEXT PRIMARY KEY, layer_index INTEGER, bank_kind TEXT, "
            "expert_index INTEGER, neuron_count INTEGER, bank_opportunities INTEGER, "
            "stage_capabilities_json TEXT, quantization_json TEXT)"
        )
        conn.execute(
            "INSERT INTO banks VALUES ('layer:0/anchor', 0, 'anchor', NULL, 4, 100, NULL, NULL)"
        )
        conn.execute(
            "CREATE TABLE neuron_stats (bank_identifier TEXT, neuron_index INTEGER, finite_count INTEGER, "
            "nonfinite_count INTEGER, activation_count INTEGER, positive_count INTEGER, negative_count INTEGER, "
            "zero_count INTEGER, selected_count INTEGER, pre_mask_nonzero_count INTEGER, "
            "masked_nonzero_count INTEGER, quantization_zero_count INTEGER, saturation_count INTEGER, "
            "boundary_count INTEGER, sum_abs REAL, active_sum REAL, active_abs_sum REAL, "
            "mean REAL, m2 REAL, minimum REAL, maximum REAL, PRIMARY KEY (bank_identifier, neuron_index))"
        )
        for i in range(4):
            conn.execute(
                "INSERT INTO neuron_stats VALUES ('layer:0/anchor', ?, 100, 0, 10, 5, 5, 90, NULL, NULL, NULL, NULL, NULL, NULL, 1.0, 1.0, 1.0, 0.1, 0.01, -1.0, 1.0)",
                (i,),
            )
        conn.commit()
    return manifest


@pytest.fixture
def synthetic_split_environment(tmp_path: Path):
    """Set up synthetic probe split and registry."""
    probe_file = tmp_path / "probe.jsonl"
    probe_rows = [
        {"row_id": "probe_001", "text": PROBE_MARKER, "value": 42},
        {"row_id": "probe_002", "text": "SECOND_PROBE_ROW", "value": 99},
    ]
    probe_file.write_text("".join(json.dumps(r) + "\n" for r in probe_rows), encoding="utf-8")
    probe_hash = hashlib.sha256(probe_file.read_bytes()).hexdigest()

    reg_file = tmp_path / "split_registry.json"
    registry = {
        "probe": {"path": str(probe_file), "status": "frozen", "sha256": probe_hash},
        "final_eval": {"path": str(tmp_path / "final.jsonl"), "status": "frozen", "sha256": "0" * 64},
    }
    reg_file.write_text(json.dumps(registry), encoding="utf-8")
    log_file = tmp_path / "split_access.log"
    return {"probe_file": probe_file, "registry_file": reg_file, "registry": registry, "probe_hash": probe_hash, "log_file": log_file}


# ----------------------------------------------------------------------
# 1. CLI Route Tests
# ----------------------------------------------------------------------

def test_cli_route_rejects_unauthorized_probe_access(synthetic_split_environment, capsys):
    env = synthetic_split_environment
    # Attempting to read probe with unauthorized principal 'selection_search'
    exit_code = split_access_cli_main([
        "read",
        "--split", "probe",
        "--principal", "selection_search",
        "--purpose", "tuning attempt",
        "--registry", str(env["registry_file"]),
        "--log", str(env["log_file"]),
    ])
    assert exit_code == 2
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert PROBE_MARKER not in captured.out
    assert PROBE_MARKER not in captured.err

    # Check denial was logged without row text
    log_text = env["log_file"].read_text(encoding="utf-8")
    assert '"decision": "denied"' in log_text
    assert PROBE_MARKER not in log_text


def test_cli_route_allows_authorized_monitor_access(synthetic_split_environment, capsys):
    env = synthetic_split_environment
    # Authorized monitor with candidate and split hash
    exit_code = split_access_cli_main([
        "read",
        "--split", "probe",
        "--principal", "monitor",
        "--purpose", "overfit monitoring",
        "--registry", str(env["registry_file"]),
        "--log", str(env["log_file"]),
        "--candidate-id", "cand_v1",
        "--split-hash", env["probe_hash"],
    ])
    assert exit_code == 0
    captured = capsys.readouterr()
    rows = json.loads(captured.out)
    assert len(rows) == 2
    assert rows[0]["row_id"] == "probe_001"


def test_cli_export_subcommand_rejects_protected_run(tmp_path: Path):
    protected_run = tmp_path / "protected_run"
    _build_synthetic_run(protected_run, scope="probe", protected=True)
    out_csv = tmp_path / "unauthorized_export.csv"

    ret = cli_main(["export", "--run", str(protected_run), "--format", "csv", "--output", str(out_csv)])
    assert ret == 2
    assert not out_csv.exists()


# ----------------------------------------------------------------------
# 2. Export Route Tests
# ----------------------------------------------------------------------

def test_export_route_enforces_split_guard(tmp_path: Path):
    protected_run = tmp_path / "probe_run"
    _build_synthetic_run(protected_run, scope="probe", protected=True)
    out_csv = tmp_path / "export.csv"
    log_file = tmp_path / "export_access.log"

    # Default export principal is denied
    with pytest.raises(SplitAccessDenied):
        export_csv(protected_run, out_csv, principal="export", log_path=log_file)
    assert not out_csv.exists()

    # Authorized audit principal passes
    rows = export_csv(protected_run, out_csv, principal="e047_audit", log_path=log_file)
    assert rows > 0
    assert out_csv.is_file()


# ----------------------------------------------------------------------
# 3. Server API and Viewer Data Routes Tests
# ----------------------------------------------------------------------

def test_server_api_and_viewer_data_routes_reject_unauthorized_viewer(tmp_path: Path):
    run_root = tmp_path / "runs"
    run_dir = run_root / "run_probe_01"
    _build_synthetic_run(run_dir, scope="probe", protected=True)

    server = create_server(run_root, port=0)
    server_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{server_port}"
    try:
        # Route 1: Run details
        req_details = Request(f"{base_url}/api/runs/run_probe_01")
        with pytest.raises(HTTPError) as exc_info:
            urlopen(req_details)
        assert exc_info.value.code == 403

        # Route 2: Viewer bank details
        req_bank = Request(f"{base_url}/api/runs/run_probe_01/banks/layer:0/anchor")
        with pytest.raises(HTTPError) as exc_info:
            urlopen(req_bank)
        assert exc_info.value.code == 403

        # Route 3: Viewer export
        req_export = Request(f"{base_url}/api/runs/run_probe_01/export/neurons.csv")
        with pytest.raises(HTTPError) as exc_info:
            urlopen(req_export)
        assert exc_info.value.code == 403

        # Route 4: Authorized principal with header passes
        req_auth = Request(f"{base_url}/api/runs/run_probe_01", headers={"X-Principal": "monitor"})
        with urlopen(req_auth) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode())
            assert data["run_id"] == "run_probe_01"
    finally:
        server.shutdown()
        server.server_close()


# ----------------------------------------------------------------------
# 4. Bundle Route Tests
# ----------------------------------------------------------------------

def test_bundle_route_rejects_protected_split_runs(tmp_path: Path):
    spec = {
        "source_runs": [
            {"run_id": "run_probe_01", "fingerprint": "sha256-fp", "scope": "probe", "protected": True}
        ],
        "notes": "Bundle targeting protected split",
    }
    out_bundle = tmp_path / "protected_bundle.zip"

    # Default principal 'bundle' is unauthorized
    with pytest.raises(SplitAccessDenied, match="protected split"):
        create_bundle(spec, out_bundle, principal="bundle")

    # Authorized monitor principal passes
    out = create_bundle(spec, out_bundle, principal="monitor")
    assert out.is_file()


# ----------------------------------------------------------------------
# 5. Indirect Joins Route Tests
# ----------------------------------------------------------------------

def test_indirect_join_route_rejects_unauthorized_probe_rows(synthetic_split_environment, tmp_path: Path):
    env = synthetic_split_environment
    records = [
        {"row_id": "probe_001", "checkpoint_id": "cp1", "decode_mode": "shipped", "verdict": "right", "margin": 1.0},
    ]

    with pytest.raises(SplitAccessDenied):
        join_row_history_with_split(
            records,
            split="probe",
            principal="selection_search",
            purpose="indirect join on row_id",
            registry=env["registry"],
            log_path=env["log_file"],
        )

    # Confirm log has no marker text
    assert PROBE_MARKER not in env["log_file"].read_text(encoding="utf-8")

    # Guard join denies protected split tags
    tagged_records = [
        {"row_id": "probe_001", "split": "probe", "checkpoint_id": "cp1", "decode_mode": "shipped", "verdict": "right", "margin": 0.5}
    ]
    with pytest.raises(SplitAccessDenied):
        guard_row_join(tagged_records, principal="unauthorized_caller", purpose="join", log_path=env["log_file"])


# ----------------------------------------------------------------------
# 6. Retry Route Tests
# ----------------------------------------------------------------------

def test_retry_route_denials_are_tamper_chained_and_each_logged(synthetic_split_environment):
    env = synthetic_split_environment
    log_file = env["log_file"]

    # 4 repeated retries after initial denial
    for i in range(5):
        with pytest.raises(SplitAccessDenied):
            read_split_rows(
                "probe",
                principal="selection_search",
                purpose=f"retry attempt {i}",
                registry=env["registry"],
                log_path=log_file,
            )

    entries = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 5
    for entry in entries:
        assert entry["decision"] == "denied"
        assert entry["split"] == "probe"
        assert entry["principal"] == "selection_search"

    # Cryptographic SHA-256 chain verification: each event hashes previous
    prev_hash = "0" * 64
    for entry in entries:
        digest = entry["event_sha256"]
        copied = dict(entry)
        copied.pop("event_sha256")
        assert copied["previous_event_sha256"] == prev_hash
        expected_digest = hashlib.sha256(json.dumps(copied, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        assert digest == expected_digest
        prev_hash = digest


# ----------------------------------------------------------------------
# 7. Adversarial & Null-vs-Zero Route Tests
# ----------------------------------------------------------------------

def test_adversarial_tampered_split_hash_and_null_vs_zero_split_hash(synthetic_split_environment):
    env = synthetic_split_environment
    # Case A: Missing/None split_hash vs real 64-char hash
    with pytest.raises(SplitAccessDenied, match="explicit candidate ID and split hash"):
        read_split_rows("probe", principal="monitor", purpose="check", registry=env["registry"], log_path=env["log_file"], candidate_id="cand_1", split_hash=None)

    # Case B: Adversarial wrong hash (all zeros)
    with pytest.raises(SplitAccessDenied, match="hash does not match"):
        read_split_rows("probe", principal="monitor", purpose="tamper", registry=env["registry"], log_path=env["log_file"], candidate_id="cand_1", split_hash="0" * 64)

    # Case C: Final eval is NEVER accessible through this guard for any principal
    for principal in ("monitor", "e047_audit", "selection_search", "root"):
        with pytest.raises(SplitAccessDenied, match="final_eval is not readable"):
            read_split_rows("final_eval", principal=principal, purpose="read", registry=env["registry"], log_path=env["log_file"])

import hashlib
import json

import pytest

from tools.ffn_observatory.research.dream_pass import dream_pass
from tools.ffn_observatory.research.findings import append_finding


def test_findings_revisions_are_immutable_and_evidence_must_exist(tmp_path):
    root = tmp_path / "evidence"
    root.mkdir()
    artifact = root / "result.json"
    artifact.write_text('{"accuracy": 0}', encoding="utf-8")
    ledger_path = tmp_path / "ledger.json"
    base = {"finding_id": "R49-demo", "claim": "Accuracy was 0 on fixture.", "author": "test",
            "evidence": [{"path": "result.json", "run_id": "fixture-run", "row_metric": "accuracy"}],
            "measurement_label": "[synthetic]", "scope": "one synthetic row", "status": "proposed"}
    first = append_finding(ledger_path, base, root)
    first_copy = json.loads(ledger_path.read_text())["findings"]["R49-demo"]["revisions"][0]
    with pytest.raises(ValueError, match="dangling evidence"):
        append_finding(ledger_path, {**base, "evidence": [{"path": "absent.json"}]}, root)
    second = append_finding(ledger_path, {**base, "claim": "Accuracy was 0 on fixture; rerun agrees.", "status": "supported"}, root)
    ledger = json.loads(ledger_path.read_text())
    assert first["revision"] == 1 and second["revision"] == 2
    assert ledger["findings"]["R49-demo"]["revisions"][0] == first_copy
    assert second["prior_revision_sha256"] == hashlib.sha256(json.dumps(first_copy, sort_keys=True).encode()).hexdigest()


def test_findings_flag_unsupported_numeric_and_reject_device_label(tmp_path):
    root = tmp_path / "evidence"
    root.mkdir()
    base = {"finding_id": "f", "claim": "Measured 12 cycles", "author": "test", "evidence": [],
            "measurement_label": "[host]", "scope": "fixture", "status": "supported"}
    with pytest.raises(ValueError, match="requires an evidence"):
        append_finding(tmp_path / "ledger.json", base, root)
    with pytest.raises(ValueError, match="device evidence"):
        append_finding(tmp_path / "ledger.json", {**base, "measurement_label": "[device]"}, root)


def test_dream_pass_detects_stale_fact_evidence_and_keeps_inputs_unchanged(tmp_path):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    artifact = evidence / "metric.txt"
    artifact.write_text("value=3", encoding="utf-8")
    ledger = tmp_path / "ledger.json"
    append_finding(ledger, {"finding_id": "R49-a", "claim": "Value is 3.", "author": "test",
                           "evidence": [{"path": "metric.txt"}], "measurement_label": "[synthetic]",
                           "scope": "fixture", "status": "supported"}, evidence)
    state, facts = tmp_path / "STATE.md", tmp_path / "FACTS.md"
    state.write_text("# State\nR49-a is summarized here.\n", encoding="utf-8")
    facts.write_text("- R49-a links a checked result.\n- R77 is unsupported.\n", encoding="utf-8")
    paths = (state, facts, ledger)
    hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report = dream_pass(state, facts, ledger, evidence)
    assert report["input_hashes_unchanged"] is True
    assert report["answers"][0]["answer"] == ["R49-a"]
    assert report["answers"][2]["status"] == "answered"
    assert any(item["classification"] == "noisy" for item in report["proposed_cleanup"]["items"])
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths} == hashes


def test_dream_pass_flags_dangling_artifact_as_unknown(tmp_path):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"schema": "ffn-findings-ledger-v1", "findings": {
        "R49-b": {"revisions": [{"finding_id": "R49-b", "claim": "x", "status": "supported",
                                    "evidence": [{"path": "gone", "sha256": "0" * 64}],
                                    "measurement_label": ["[synthetic]"]}]}}}), encoding="utf-8")
    state, facts = tmp_path / "STATE.md", tmp_path / "FACTS.md"
    state.write_text("R49-b\n", encoding="utf-8")
    facts.write_text("R49-b\n", encoding="utf-8")
    report = dream_pass(state, facts, ledger, evidence)
    assert report["answers"][2]["status"] == "unknown"
    assert report["reconciliation"]["evidence_issues"][0]["issue"] == "missing_or_stale"

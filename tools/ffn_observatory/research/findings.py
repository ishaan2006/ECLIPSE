"""Append-only, versioned findings with validated artifact references."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

SCHEMA = "ffn-findings-ledger-v1"
STATUSES = {"proposed", "supported", "refuted", "inconclusive", "superseded"}
LABELS = {"[host]", "[host-int]", "[CEmu-standin-rom]", "[ESTIMATE]", "[device]", "[synthetic]"}
NUMBER = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?:%|\b)")


def _read_ledger(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema": SCHEMA, "findings": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA or not isinstance(data.get("findings"), dict):
        raise ValueError("unsupported findings ledger schema")
    return data


def validate_finding(finding: dict[str, Any], evidence_root: Path, prior: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate a finding revision and return a normalized immutable record."""
    required = ("finding_id", "claim", "author", "evidence", "measurement_label", "scope", "status")
    missing = [key for key in required if key not in finding]
    if missing:
        raise ValueError(f"finding missing required fields: {', '.join(missing)}")
    finding_id, claim = finding["finding_id"], finding["claim"]
    if not isinstance(finding_id, str) or not finding_id.strip():
        raise ValueError("finding_id must be a non-empty string")
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("claim must be a non-empty string")
    if finding["status"] not in STATUSES:
        raise ValueError(f"invalid claim status: {finding['status']!r}")
    labels = finding["measurement_label"]
    if isinstance(labels, str):
        labels = [labels]
    if not isinstance(labels, list) or not labels or any(label not in LABELS for label in labels):
        raise ValueError("measurement_label must contain supported evidence labels")
    if "[device]" in labels and not any(
            isinstance(item, dict) and item.get("device_evidence") for item in finding.get("evidence", [])):
        raise ValueError("[device] claims require a device evidence record")
    evidence = finding["evidence"]
    if not isinstance(evidence, list):
        raise TypeError("evidence must be a list")
    normalized_evidence = []
    for item in evidence:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise TypeError("each evidence reference requires a path")
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"evidence path must be relative to evidence_root: {relative}")
        path = (evidence_root / relative).resolve()
        if not path.is_relative_to(evidence_root.resolve()) or not path.is_file():
            raise ValueError(f"dangling evidence reference: {relative}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = item.get("sha256")
        if expected is not None and expected != digest:
            raise ValueError(f"stale evidence reference: {relative}")
        normalized_evidence.append({"path": relative.as_posix(), "sha256": digest,
                                    "run_id": item.get("run_id"), "row_metric": item.get("row_metric")})
    if NUMBER.search(claim):
        for label in labels:
            if label in {"[host]", "[host-int]", "[CEmu-standin-rom]", "[device]"} and not normalized_evidence:
                raise ValueError("numeric measured claim requires an evidence artifact")
    revision = {key: finding[key] for key in required}
    revision["measurement_label"] = list(labels)
    revision["evidence"] = normalized_evidence
    revision["hypothesis_hash"] = finding.get("hypothesis_hash")
    if prior:
        revision["revision"] = len(prior.get("revisions", [])) + 1
        revision["prior_revision_sha256"] = hashlib.sha256(
            json.dumps(prior["revisions"][-1], sort_keys=True).encode()).hexdigest()
    else:
        revision["revision"] = 1
        revision["prior_revision_sha256"] = None
    return revision


def append_finding(ledger_path: str | Path, finding: dict[str, Any], evidence_root: str | Path) -> dict[str, Any]:
    """Append a revision without modifying any historical revision."""
    ledger_path, evidence_root = Path(ledger_path), Path(evidence_root)
    ledger = _read_ledger(ledger_path)
    prior = ledger["findings"].get(finding.get("finding_id"))
    revision = validate_finding(finding, evidence_root, prior)
    revisions = list(prior["revisions"]) if prior else []
    revisions.append(revision)
    ledger["findings"][finding["finding_id"]] = {"revisions": revisions}
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return revision


def proposed_summary_fragment(ledger_path: str | Path) -> str:
    """Render an explicitly proposed summary; never edit project progress files."""
    ledger = _read_ledger(Path(ledger_path))
    lines = ["<!-- PROPOSED findings summary; review before use. -->"]
    for finding_id, record in sorted(ledger["findings"].items()):
        latest = record["revisions"][-1]
        labels = ", ".join(latest["measurement_label"])
        lines.append(f"- {finding_id} ({latest['status']}; {labels}): {latest['claim']}")
    return "\n".join(lines) + "\n"

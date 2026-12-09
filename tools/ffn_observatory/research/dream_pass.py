"""Evidence reconciliation over explicitly supplied memory files; read-only."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .findings import _read_ledger

DREAM_PASS_VERSION = "dream-pass-v1"
QUESTIONS = (
    {"id": "Q1", "question": "Which findings are currently supported?", "kind": "finding_status"},
    {"id": "Q2", "question": "Which findings have refuted or inconclusive status?", "kind": "finding_status_negative"},
    {"id": "Q3", "question": "Do memory facts agree with referenced evidence?", "kind": "evidence_consistency"},
)
FACT_LINE = re.compile(r"^\s*[-*]?\s*(?:\[([^\]]+)\]\s*)?(.*?)\s*$")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dream_pass(state_path: str | Path, facts_path: str | Path, ledger_path: str | Path,
               evidence_root: str | Path) -> dict[str, Any]:
    """Answer fixed questions and propose cleanup classifications without writes."""
    state_path, facts_path, ledger_path, evidence_root = map(Path, (state_path, facts_path, ledger_path, evidence_root))
    inputs = (state_path, facts_path, ledger_path)
    before = {str(path): _sha(path) for path in inputs}
    state_text = state_path.read_text(encoding="utf-8")
    facts_text = facts_path.read_text(encoding="utf-8")
    ledger = _read_ledger(ledger_path)
    supported, negative, evidence_issues = [], [], []
    for finding_id, record in sorted(ledger["findings"].items()):
        revision = record["revisions"][-1]
        (supported if revision["status"] == "supported" else negative if revision["status"] in
         {"refuted", "inconclusive", "superseded"} else []).append(finding_id)
        for item in revision["evidence"]:
            candidate = (evidence_root / item["path"]).resolve()
            if (not candidate.is_relative_to(evidence_root.resolve()) or not candidate.is_file() or
                    _sha(candidate) != item["sha256"]):
                evidence_issues.append({"finding_id": finding_id, "evidence": item["path"], "issue": "missing_or_stale"})
    state_ids = set(re.findall(r"\b(?:R\d{2,3}|F\d{2}|I\d{2})\b", state_text))
    fact_ids = set(re.findall(r"\b(?:R\d{2,3}|F\d{2}|I\d{2})\b", facts_text))
    known_ids = set(ledger["findings"])
    answers = [
        {"question_id": "Q1", "answer": supported or None,
         "evidence": [f"ledger:{item}" for item in supported], "status": "answered" if supported else "unknown"},
        {"question_id": "Q2", "answer": negative or None,
         "evidence": [f"ledger:{item}" for item in negative], "status": "answered" if negative else "unknown"},
        {"question_id": "Q3", "answer": None if evidence_issues else "all ledger evidence references resolve",
         "evidence": ["ledger:evidence"] if not evidence_issues else [f"ledger:{x['finding_id']}" for x in evidence_issues],
         "status": "unknown" if evidence_issues else "answered"},
    ]
    memory_items = []
    for source, content, ids in (("STATE", state_text, state_ids), ("FACTS", facts_text, fact_ids)):
        for line_number, line in enumerate(content.splitlines(), 1):
            match = FACT_LINE.match(line)
            text = match.group(2).strip() if match else line.strip()
            if not text or text.startswith("#"):
                continue
            linked = sorted(set(re.findall(r"\b(?:R\d{2,3}|F\d{2}|I\d{2})\b", text)))
            if not linked:
                continue
            category = "buried" if source == "STATE" and linked[0] in fact_ids else "scattered"
            if any(identifier not in known_ids for identifier in linked):
                category = "noisy"
            memory_items.append({"source": source, "line": line_number, "text": text,
                                 "references": linked, "classification": category,
                                 "evidence": [f"ledger:{identifier}" for identifier in linked if identifier in known_ids]})
    result = {
        "schema": DREAM_PASS_VERSION,
        "questions": list(QUESTIONS),
        "answers": answers,
        "reconciliation": {"evidence_issues": evidence_issues, "state_feature_ids": sorted(state_ids),
                           "facts_feature_ids": sorted(fact_ids)},
        "proposed_cleanup": {"source_hashes": before, "items": memory_items,
                             "notes": "Proposal only; no source files were modified."},
    }
    after = {str(path): _sha(path) for path in inputs}
    if before != after:
        raise RuntimeError("read-only guarantee violated: an input hash changed")
    result["input_hashes_unchanged"] = True
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--facts", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--evidence-root", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Optional report path; inputs remain read-only")
    args = parser.parse_args()
    report = dream_pass(args.state, args.facts, args.ledger, args.evidence_root)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()

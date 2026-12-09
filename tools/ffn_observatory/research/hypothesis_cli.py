"""Hypothesis stamping command (O48 / R48).

    check:  python -m tools.ffn_observatory.research.hypothesis_cli check --repo . --hypothesis hypothesis.md
    stamp:  python -m tools.ffn_observatory.research.hypothesis_cli stamp --repo . --hypothesis hypothesis.md \
                --output STAMP.json

A hypothesis is accepted only when it is committed at HEAD with bytes equal to the committed blob, and its headings
cover the required fields: planned change, prediction, kill criterion (falsifying numeric gate), baseline, and split and
decode mode. The stamp records the commit, blob hash, and content hash, and is written once (never overwritten).
Exit status: 0 accepted, 1 blocked (absent, uncommitted, changed, or incomplete), 2 invalid use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from tools.ffn_observatory.research.hypotheses import COMMITTED_MATCHING, check_hypothesis_stamp

REQUIRED_SECTIONS = {
    "planned change": "planned change",
    "prediction": "prediction",
    "kill criterion": "kill criterion",
    "baseline": "baseline",
    "split and decode mode": "split",
}


def _missing_sections(text: str) -> list[str]:
    headings = [line.lstrip("#").strip().lower() for line in text.splitlines() if line.lstrip().startswith("#")]
    missing = []
    for label, keyword in REQUIRED_SECTIONS.items():
        if not any(keyword in heading for heading in headings):
            missing.append(label)
    return missing


def assess(repository: Path, relative_path: str) -> dict:
    stamp = check_hypothesis_stamp(repository, relative_path)
    report = {
        "status": stamp.status,
        "relative_path": relative_path,
        "head_commit": stamp.head_commit,
        "committed_blob_sha": stamp.committed_blob_sha,
        "working_blob_sha": stamp.working_blob_sha,
        "missing_sections": [],
    }
    if stamp.status != COMMITTED_MATCHING:
        return report
    text = (Path(repository) / relative_path).read_text(encoding="utf-8")
    report["missing_sections"] = _missing_sections(text)
    if report["missing_sections"]:
        report["status"] = "incomplete"
    report["content_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    subcommands = parser.add_subparsers(dest="command", required=True)
    check = subcommands.add_parser("check")
    check.add_argument("--repo", required=True, type=Path)
    check.add_argument("--hypothesis", required=True)
    stamp = subcommands.add_parser("stamp")
    stamp.add_argument("--repo", required=True, type=Path)
    stamp.add_argument("--hypothesis", required=True)
    stamp.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args(argv)
    try:
        report = assess(arguments.repo, arguments.hypothesis)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    accepted = report["status"] == COMMITTED_MATCHING and not report["missing_sections"]
    if arguments.command == "check":
        print(json.dumps(report, sort_keys=True))
        return 0 if accepted else 1
    if not accepted:
        print(json.dumps(report, sort_keys=True))
        return 1
    if arguments.output.exists():
        print(f"error: refusing to overwrite existing stamp {arguments.output}", file=sys.stderr)
        return 2
    record = dict(report, stamped_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
                  commit=report["head_commit"], hypothesis_blob_sha=report["committed_blob_sha"])
    arguments.output.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""F53 final-candidate probe audit; probe access is fixed to F52's audit principal."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.ffn_observatory.research.probe_audit import audit_frozen_probe


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path, help="candidate probe score JSONL (row_id/class/digit_length/correct)")
    parser.add_argument("frozen_directory", type=Path)
    parser.add_argument("access_log", type=Path)
    parser.add_argument("--role", default="audit", help="caller role (default: audit)")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.candidate.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = audit_frozen_probe(rows, frozen_directory=args.frozen_directory, log_path=args.access_log, role=args.role)
    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    return 1 if report["flagged_buckets"] else 0

if __name__ == "__main__":
    raise SystemExit(main())

"""Read-only CLI for the ongoing experiment hygiene diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.ffn_observatory.research.claim_checker import audit_all_numbers
from tools.ffn_observatory.research.experiment_dag import build_experiment_dag
from tools.ffn_observatory.research.explain import explain_record
from tools.ffn_observatory.research.jaccard_stuck_detector import scan_experiment_hypotheses
from tools.ffn_observatory.research.prediction_scoreboard import load_experiment_scoreboard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("dag", "scoreboard", "stuck"):
        command = commands.add_parser(name)
        command.add_argument("--root", type=Path, default=Path.cwd())
    claims = commands.add_parser("claims")
    claims.add_argument("document", type=Path)
    claims.add_argument("--root", type=Path, default=Path.cwd())
    explain = commands.add_parser("explain")
    explain.add_argument("records", type=Path)
    explain.add_argument("row_id")
    explain.add_argument("--max-characters", type=int, default=1200)
    args = parser.parse_args(argv)
    if args.command == "dag":
        result = build_experiment_dag(args.root)
    elif args.command == "scoreboard":
        result = load_experiment_scoreboard(args.root)
    elif args.command == "stuck":
        result = scan_experiment_hypotheses(args.root)
    elif args.command == "claims":
        result = audit_all_numbers(args.document, args.root)
    else:
        print(explain_record(args.records, args.row_id, max_characters=args.max_characters))
        return 0
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

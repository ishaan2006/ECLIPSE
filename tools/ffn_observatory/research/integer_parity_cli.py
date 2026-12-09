"""Command line entry points for R41 stage parity, R42 gated accuracy gap, and final-output agreement.

Exit codes: stage -> 0 matched, 1 diverged, 2 unavailable; gap -> 0 complete, 2 blocked;
final-output -> 0 agreement, 1 disagreement. Output is JSON on stdout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.ffn_observatory.research.integer_parity import (
    accuracy_gap,
    compare_outputs,
    compare_stage_traces,
    read_side_file,
)


def _load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _stage(arguments: argparse.Namespace) -> int:
    _qat_header, qat_records = read_side_file(arguments.qat, "qat")
    _integer_header, integer_records = read_side_file(arguments.integer, "integer")
    report = compare_stage_traces(_load_json(arguments.plan), qat_records, integer_records)
    print(json.dumps(report, indent=2, sort_keys=True))
    return {"matched": 0, "diverged": 1, "unavailable": 2}[report["status"]]


def _gap(arguments: argparse.Namespace) -> int:
    qat_header, qat_records = read_side_file(arguments.qat, "qat")
    integer_header, integer_records = read_side_file(arguments.integer, "integer")
    report = accuracy_gap(
        qat_records,
        integer_records,
        qat_provenance=qat_header.get("provenance"),
        integer_provenance=integer_header.get("provenance"),
        expected_rows=arguments.expected_rows,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "complete" else 2


def _final_output(arguments: argparse.Namespace) -> int:
    _qat_header, qat_records = read_side_file(arguments.qat, "qat")
    _integer_header, integer_records = read_side_file(arguments.integer, "integer")
    report = compare_outputs(qat_records, integer_records)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["final_output_agreement"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    stage = commands.add_parser("stage", help="R41 earliest-divergence stage comparison")
    stage.add_argument("--plan", type=Path, required=True, help="ffn_stage_plan_v1 JSON file")
    stage.add_argument("--qat", type=Path, required=True)
    stage.add_argument("--integer", type=Path, required=True)
    stage.set_defaults(handler=_stage)

    gap = commands.add_parser("gap", help="R42 paired QAT-versus-integer accuracy gap (provenance-gated)")
    gap.add_argument("--qat", type=Path, required=True)
    gap.add_argument("--integer", type=Path, required=True)
    gap.add_argument("--expected-rows", type=int, default=133)
    gap.set_defaults(handler=_gap)

    final = commands.add_parser("final-output", help="final-output agreement only; not a parity claim")
    final.add_argument("--qat", type=Path, required=True)
    final.add_argument("--integer", type=Path, required=True)
    final.set_defaults(handler=_final_output)

    arguments = parser.parse_args()
    return arguments.handler(arguments)


if __name__ == "__main__":
    raise SystemExit(main())

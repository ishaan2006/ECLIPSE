"""Paired selection gate as a command (O46 / R46).

Usage:
    PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.research.paired_gate_cli \
        --incumbent incumbent.json --candidate candidate.json [--final-metrics metrics.json] [--json]

Input files: {"decode_mode": "...", "outcomes": {"row_id": true | false | null}}; null means unscored.
Final metrics: {"45_token_loss": float, "story_loss": float, "syntax_rate": float}; absent keys are pending.

Exit status: 0 pass, 1 fail, 3 pending, 2 invalid input. A pending result is never printed or counted as a pass.
The overall status is pass only when the selection gate passes and every requested final check passes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.ffn_observatory.research.gates import (
    GATE_FAIL,
    GATE_PASS,
    GATE_PENDING,
    evaluate_final_no_regression,
    evaluate_paired_selection_gate,
)

EXIT_CODES = {GATE_PASS: 0, GATE_FAIL: 1, GATE_PENDING: 3}


def _load_outcomes(path: Path) -> tuple[str, dict]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or "decode_mode" not in document or "outcomes" not in document:
        raise ValueError(f"{path}: expected an object with decode_mode and outcomes")
    outcomes = document["outcomes"]
    if not isinstance(outcomes, dict):
        raise TypeError(f"{path}: outcomes must be an object")
    for row_id, value in outcomes.items():
        if value is not None and not isinstance(value, bool):
            raise TypeError(f"{path}: outcome for {row_id!r} must be true, false, or null")
    return str(document["decode_mode"]), outcomes


def evaluate(incumbent_path: Path, candidate_path: Path, final_metrics_path: Path | None) -> dict:
    incumbent_mode, incumbent = _load_outcomes(incumbent_path)
    candidate_mode, candidate = _load_outcomes(candidate_path)
    selection = evaluate_paired_selection_gate(
        incumbent, candidate, incumbent_mode=incumbent_mode, candidate_mode=candidate_mode
    )
    summary = {
        "selection_status": selection.status,
        "row_count": selection.row_count,
        "wins_b": selection.wins_b,
        "losses_c": selection.losses_c,
        "net_gain_rows": selection.net_gain_rows,
        "one_sided_p_value": selection.one_sided_p_value,
        "unscored_row_ids": list(selection.unscored_row_ids),
        "protocol_version": selection.protocol_version,
        "reason": selection.reason,
    }
    if selection.status != GATE_PASS:
        summary["status"] = selection.status
        summary["no_regression"] = None
        return summary
    if final_metrics_path is None:
        summary["status"] = GATE_PASS
        summary["no_regression"] = None
        return summary
    metrics = json.loads(final_metrics_path.read_text(encoding="utf-8"))
    outcomes = evaluate_final_no_regression(metrics)
    summary["no_regression"] = outcomes
    if any(value == GATE_FAIL for value in outcomes.values()):
        summary["status"] = GATE_FAIL
    elif any(value == GATE_PENDING for value in outcomes.values()):
        summary["status"] = GATE_PENDING
    else:
        summary["status"] = GATE_PASS
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--incumbent", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--final-metrics", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        summary = evaluate(arguments.incumbent, arguments.candidate, arguments.final_metrics)
    except (ValueError, TypeError, OSError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if arguments.json:
        print(json.dumps(summary, sort_keys=True))
    else:
        print(f"status={summary['status']} b={summary['wins_b']} c={summary['losses_c']} "
              f"net={summary['net_gain_rows']} p={summary['one_sided_p_value']} [host]")
    return EXIT_CODES[summary["status"]]


if __name__ == "__main__":
    raise SystemExit(main())

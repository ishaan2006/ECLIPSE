"""O46 / R46 paired gate calculator as a tool: acceptance test (written before the CLI).

Inputs: two JSON files mapping row_id to outcome (true correct, false wrong, null unscored), plus the decode mode.
Exit status: 0 pass, 1 fail, 3 pending (any unscored row or a missing final check), 2 invalid input (mismatched rows
or modes, bad JSON). A pending or failed gate is never printed as a pass.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, outcomes: dict, mode: str = "shipped") -> Path:
    path.write_text(json.dumps({"decode_mode": mode, "outcomes": outcomes}), encoding="utf-8")
    return path


def _run(*arguments: str) -> subprocess.CompletedProcess:
    environment = dict(os.environ, PYTHONPATH=str(REPOSITORY_ROOT))
    return subprocess.run([sys.executable, "-m", "tools.ffn_observatory.research.paired_gate_cli", *arguments],
                          cwd=REPOSITORY_ROOT, env=environment, capture_output=True, text=True, check=False)


def _pair(tmp_path, wins: int, losses: int, neutral: int = 0):
    incumbent, candidate = {}, {}
    index = 0
    for _ in range(wins):
        incumbent[f"r{index:03d}"], candidate[f"r{index:03d}"] = False, True
        index += 1
    for _ in range(losses):
        incumbent[f"r{index:03d}"], candidate[f"r{index:03d}"] = True, False
        index += 1
    for _ in range(neutral):
        incumbent[f"r{index:03d}"], candidate[f"r{index:03d}"] = True, True
        index += 1
    return _write(tmp_path / "inc.json", incumbent), _write(tmp_path / "cand.json", candidate)


def test_passing_selection_gate_exits_zero_and_prints_the_counts(tmp_path) -> None:
    incumbent, candidate = _pair(tmp_path, wins=5, losses=0, neutral=10)
    result = _run("--incumbent", str(incumbent), "--candidate", str(candidate), "--json")
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["status"] == "pass"
    assert (summary["wins_b"], summary["losses_c"], summary["net_gain_rows"]) == (5, 0, 5)
    assert summary["one_sided_p_value"] == pytest.approx(1 / 32)


def test_failing_gate_exits_one_and_is_never_printed_as_pass(tmp_path) -> None:
    incumbent, candidate = _pair(tmp_path, wins=4, losses=0)
    result = _run("--incumbent", str(incumbent), "--candidate", str(candidate), "--json")
    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "fail"


def test_unscored_row_exits_three_pending(tmp_path) -> None:
    incumbent, candidate = _pair(tmp_path, wins=6, losses=0)
    document = json.loads(candidate.read_text())
    document["outcomes"]["r000"] = None
    candidate.write_text(json.dumps(document))
    result = _run("--incumbent", str(incumbent), "--candidate", str(candidate), "--json")
    assert result.returncode == 3
    assert json.loads(result.stdout)["status"] == "pending"


def test_mismatched_rows_exit_two(tmp_path) -> None:
    incumbent, candidate = _pair(tmp_path, wins=2, losses=0)
    dropped = json.loads(candidate.read_text())
    del dropped["outcomes"]["r000"]
    candidate.write_text(json.dumps(dropped))
    result = _run("--incumbent", str(incumbent), "--candidate", str(candidate), "--json")
    assert result.returncode == 2
    assert "row sets differ" in result.stderr


def test_mismatched_decode_modes_exit_two(tmp_path) -> None:
    incumbent, candidate = _pair(tmp_path, wins=2, losses=0)
    candidate.write_text(json.dumps({"decode_mode": "strip929", "outcomes": json.loads(candidate.read_text())["outcomes"]}))
    result = _run("--incumbent", str(incumbent), "--candidate", str(candidate), "--json")
    assert result.returncode == 2
    assert "decode modes differ" in result.stderr


def test_final_no_regression_metrics_missing_make_the_run_pending(tmp_path) -> None:
    incumbent, candidate = _pair(tmp_path, wins=5, losses=0)
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"45_token_loss": 3.0}), encoding="utf-8")
    result = _run("--incumbent", str(incumbent), "--candidate", str(candidate), "--final-metrics", str(metrics),
                  "--json")
    summary = json.loads(result.stdout)
    assert summary["no_regression"] == {"45_token_loss": "pass", "story_loss": "pending", "syntax_rate": "pending"}
    assert result.returncode == 3
    assert summary["selection_status"] == "pass"
    assert summary["status"] == "pending"  # the selection gate passed, but missing final checks are never acceptance

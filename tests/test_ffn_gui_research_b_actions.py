"""Action argv and CLI invocation coverage for lane E research tools."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools.ffn_observatory.gui.actions_research_b import ACTIONS
from tools.ffn_observatory.gui.registry import (
    ParameterKind,
    build_argv_list,
    validate_action_definition,
    validate_parameter_values,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ACTION_BY_ID = {action.action_id: action for action in ACTIONS}
GOLDEN_ARGV = {
    "experiments.hygiene_claims": ("-m", "tools.ffn_observatory.research.hygiene_cli", "claims", "/sandbox/document.json", "--root=/sandbox/root.json"),
    "experiments.hygiene_dag": ("-m", "tools.ffn_observatory.research.hygiene_cli", "dag", "--root=/sandbox/root.json"),
    "experiments.hygiene_explain": ("-m", "tools.ffn_observatory.research.hygiene_cli", "explain", "/sandbox/records.json", "sample_row_id", "--max-characters=1200"),
    "experiments.hypothesis_stamp": ("-m", "tools.ffn_observatory.research.hypothesis_cli", "stamp", "--repo=/sandbox/repo.json", "--hypothesis=sample_hypothesis", "--output=/sandbox/output.json"),
    "research.bandit_dashboard": ("-m", "tools.ffn_observatory.research.bandit_dashboard", "--exploration-coefficient=0.25", "--format=table", "/sandbox/input.json"),
    "research.bonsai_forensics": ("-m", "tools.bonsai_forensics", "--bonsai=/sandbox/bonsai.json", "--base=/sandbox/base.json", "--out=/sandbox/build/out.json", "--group=128", "--chunk=2048", "--layers=sample_layers", "--selftest"),
    "research.bookmarks": ("-m", "tools.ffn_observatory.research.bookmarks", "--rows=/sandbox/rows.json", "--bookmarks=/sandbox/bookmarks.json", "--dataset-version=sample_dataset_version", "--seed=7", "--output=/sandbox/build/output.json"),
    "research.bucket_weights": ("-m", "tools.ffn_observatory.research.bucket_weights", "--errors=sample_errors", "--kl-budget-nats=0.6931471805599453"),
    "research.build_stage3_golden": ("-m", "tools.build_stage3_golden", "--checkpoint=/sandbox/checkpoint.json", "--tokenizer=/sandbox/tokenizer.json", "--output=/sandbox/build/output.json", "--group-size=16"),
    "research.data_mixture": ("-m", "tools.ffn_observatory.research.data_mixture", "--weights=/sandbox/weights.json", "--realized-batches=/sandbox/realized_batches.json", "/sandbox/corpus.json"),
    "research.dream_pass": ("-m", "tools.ffn_observatory.research.dream_pass", "--state=/sandbox/state.json", "--facts=/sandbox/facts.json", "--ledger=/sandbox/ledger.json", "--evidence-root=/sandbox/evidence_root.json", "--output=/sandbox/build/output.json"),
    "research.e039_selection_run": ("-m", "tools.ffn_observatory.research.e039_selection_run", "--stamp=build/hypothesis_stamp.json", "--hypothesis=sample_hypothesis", "--checkpoint=/sandbox/checkpoint.json", "--output=/sandbox/build/output.json", "--device=mps", "--constants=sample_constants", "--copy-scalar=0.25"),
    "research.flash_size_diff": ("-m", "tools.ffn_observatory.research.flash_size_diff", "--baseline=/sandbox/baseline.json", "--candidate=/sandbox/candidate.json", "--input=/sandbox/input.json", "--output=/sandbox/build/output.json", "--format=json"),
    "research.gradient_alignment": ("-m", "tools.ffn_observatory.research.gradient_alignment"),
    "research.gradient_conflict": ("-m", "tools.ffn_observatory.research.gradient_conflict", "--demo"),
    "research.hypothesis_check": ("-m", "tools.ffn_observatory.research.hypothesis_cli", "check", "--repo=/sandbox/repo.json", "--hypothesis=sample_hypothesis"),
    "research.kernel_cycles": ("-m", "tools.ffn_observatory.research.kernel_cycles", "--layers=/sandbox/layers.json", "--format=json", "--output=/sandbox/build/output.json", "--allow-lower-bound"),
    "research.kernel_vs_model": ("-m", "tools.ffn_observatory.research.kernel_vs_model", "--kernel=/sandbox/kernel.json", "--model=/sandbox/model.json", "--format=json", "--output=/sandbox/build/output.json", "--refuse-mixed-labels", "--allow-lower-bound", "--check-disappearing-gains"),
    "research.knob_sweep": ("-m", "tools.ffn_observatory.research.knob_sweep", "--validate-grid=/sandbox/validate_grid.json"),
    "research.latency_model": ("-m", "tools.ffn_observatory.research.latency_model", "--input=/sandbox/input.json", "--output=/sandbox/build/output.json", "--allow-lower-bound", "--target-clock-hz=1"),
    "research.mix_meter": ("-m", "tools.ffn_observatory.research.mix_meter", "--target-lambda=0.25", "/sandbox/batch_rows.json"),
    "research.monitor_drift_run": ("-m", "tools.ffn_observatory.research.monitor_drift_run", "--device=mps", "--assets-root=/sandbox/assets_root.json", "--output=/sandbox/build/output.json"),
    "research.notebook_export": ("-m", "tools.ffn_observatory.research.notebook_export", "--recipe=/sandbox/recipe.json", "--output=/sandbox/build/output.json", "--artifact-root=/sandbox/artifact_root.json", "--title=sample_title", "--timestamp=2026-11-13T00:00:00Z", "--overwrite"),
    "research.openevolve_toy_check": ("-m", "tools.openevolve_toy_check", "--output-dir=/sandbox/build/output_dir.json", "--iterations=3"),
    "research.paired_gate": ("-m", "tools.ffn_observatory.research.paired_gate_cli", "--incumbent=/sandbox/incumbent.json", "--candidate=/sandbox/candidate.json", "--final-metrics=/sandbox/final_metrics.json", "--json"),
    "research.selection_baseline": ("-m", "tools.ffn_observatory.research.selection_baseline", "--stamp=build/hypothesis_stamp.json", "--hypothesis=sample_hypothesis", "--checkpoint=/sandbox/checkpoint.json", "--output=/sandbox/build/output.json", "--device=mps"),
    "research.selection_reuse": ("-m", "tools.ffn_observatory.research.selection_reuse", "--ledger=/sandbox/ledger.json", "--status", "--risk", "--alpha=0.05", "--json"),
    "research.size_budget": ("-m", "tools.ffn_observatory.research.size_budget", "--input=/sandbox/input.json"),
    "research.split_access_count": ("-m", "tools.ffn_observatory.research.split_access", "count", "--split=sample_split", "--purpose=sample_purpose", "--registry=/sandbox/registry.json", "--log=/sandbox/build/log.json"),
    "research.split_access_read": ("-m", "tools.ffn_observatory.research.split_access", "read", "--split=sample_split", "--purpose=sample_purpose", "--registry=/sandbox/registry.json", "--log=/sandbox/build/log.json"),
}


class TestSandbox:
    def resolve_existing_path(self, path_text: str) -> Path:
        path = Path(path_text).resolve()
        return path if path.exists() else Path("/sandbox") / path.name

    def resolve_new_output_path(self, path_text: str) -> Path:
        return Path("/sandbox/build") / Path(path_text).name

    def resolve_run_directory(self, path_text: str) -> Path:
        return self.resolve_existing_path(path_text)


def values_for_action(action):
    values = {}
    for parameter in action.parameters:
        if parameter.kind is ParameterKind.BOOLEAN:
            values[parameter.name] = True
        elif parameter.kind is ParameterKind.INTEGER:
            values[parameter.name] = parameter.default if parameter.default is not None else 7
        elif parameter.kind is ParameterKind.NUMBER:
            values[parameter.name] = parameter.default if parameter.default is not None else max(0.25, parameter.minimum or 0)
        elif parameter.kind is ParameterKind.ENUM:
            values[parameter.name] = parameter.default or parameter.choices[0]
        elif parameter.kind in (ParameterKind.EXISTING_PATH_IN_REPO, ParameterKind.NEW_OUTPUT_PATH_IN_BUILD, ParameterKind.RUN_DIRECTORY):
            values[parameter.name] = str(REPOSITORY_ROOT / "build" / f"{parameter.name}.json")
        else:
            values[parameter.name] = parameter.default if parameter.default is not None else f"sample_{parameter.name}"
    return values


@pytest.mark.parametrize("action_id", sorted(ACTION_BY_ID))
def test_action_has_valid_definition_and_golden_argv(action_id: str) -> None:
    action = ACTION_BY_ID[action_id]
    validate_action_definition(action)
    values = validate_parameter_values(action, values_for_action(action), TestSandbox())
    argv = build_argv_list(action, values)

    assert tuple(argv) == GOLDEN_ARGV[action_id]
    command = argv
    assert command[:len(action.base_argv)] == list(action.base_argv)
    assert all(isinstance(argument, str) and argument for argument in argv)
    for parameter in action.parameters:
        if parameter.cli_flag and (parameter.kind is not ParameterKind.BOOLEAN or values.get(parameter.name)):
            assert any(argument == parameter.cli_flag or argument.startswith(parameter.cli_flag + "=") for argument in command)


@pytest.mark.parametrize("action_id", sorted(ACTION_BY_ID))
def test_action_cli_help_invocation(action_id: str) -> None:
    action = ACTION_BY_ID[action_id]
    if action_id == "research.gradient_alignment":
        pytest.skip("gradient_alignment intentionally has no argparse CLI; its entry point prints a library-only refusal")
    values = validate_parameter_values(action, values_for_action(action), TestSandbox())
    command = [sys.executable, *build_argv_list(action, values)]
    command.append("--help")
    completed = subprocess.run(command, cwd=REPOSITORY_ROOT, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout.lower()


def test_r52_split_access_refusal_matches_direct_cli(tmp_path: Path) -> None:
    action = ACTION_BY_ID["research.split_access_read"]
    registry_path = tmp_path / "registry.json"
    registry_path.write_text("{}", encoding="utf-8")
    log_path = tmp_path / "access.jsonl"
    raw_values = {"split": "selection", "purpose": "test", "registry": str(registry_path), "log": str(log_path)}
    validated = validate_parameter_values(action, raw_values, TestSandbox())
    gui_argv = build_argv_list(action, validated)
    gui_result = subprocess.run([sys.executable, *gui_argv], cwd=REPOSITORY_ROOT,
                                capture_output=True, text=True, check=False)
    direct_result = subprocess.run([sys.executable, *action.base_argv, "read", "--split=selection", "--purpose=test",
                                    f"--registry={registry_path}", f"--log={log_path}"], cwd=REPOSITORY_ROOT,
                                   capture_output=True, text=True, check=False)
    assert gui_result.returncode == direct_result.returncode == 2
    assert gui_result.stderr == direct_result.stderr
    assert "--principal" in gui_result.stderr


def test_o46_gate_refusal_matches_direct_cli(tmp_path: Path) -> None:
    action = ACTION_BY_ID["research.paired_gate"]
    incumbent = tmp_path / "incumbent.json"
    candidate = tmp_path / "candidate.json"
    incumbent.write_text(json.dumps({"decode_mode": "first", "outcomes": {}}), encoding="utf-8")
    candidate.write_text(json.dumps({"decode_mode": "second", "outcomes": {}}), encoding="utf-8")
    validated = validate_parameter_values(action, {
        "incumbent": str(incumbent), "candidate": str(candidate), "json": True,
    }, TestSandbox())
    gui_argv = build_argv_list(action, validated)
    gui_result = subprocess.run([sys.executable, *gui_argv], cwd=REPOSITORY_ROOT,
                                capture_output=True, text=True, check=False)
    direct_result = subprocess.run([sys.executable, *action.base_argv,
                                    f"--incumbent={incumbent}", f"--candidate={candidate}", "--json"],
                                   cwd=REPOSITORY_ROOT, capture_output=True, text=True, check=False)
    assert gui_result.returncode == direct_result.returncode == 2
    assert gui_result.stderr == direct_result.stderr
    assert "decode modes differ" in gui_result.stderr


def test_o48_hypothesis_check_refusal_matches_direct_cli(tmp_path: Path) -> None:
    action = ACTION_BY_ID["research.hypothesis_check"]
    values = {"repo": str(REPOSITORY_ROOT), "hypothesis": "build/missing-hypothesis.md"}
    validated = validate_parameter_values(action, values, TestSandbox())
    gui_argv = build_argv_list(action, validated)
    gui_result = subprocess.run([sys.executable, *gui_argv], cwd=REPOSITORY_ROOT,
                                capture_output=True, text=True, check=False)
    direct_result = subprocess.run([sys.executable, *action.base_argv, "check", f"--repo={REPOSITORY_ROOT}",
                                    "--hypothesis=build/missing-hypothesis.md"], cwd=REPOSITORY_ROOT,
                                   capture_output=True, text=True, check=False)
    assert gui_result.returncode == direct_result.returncode == 1
    assert gui_result.stderr == direct_result.stderr
    assert gui_result.stdout == direct_result.stdout


def test_no_action_offers_a_guard_bypass_parameter() -> None:
    forbidden = {"principal", "candidate_id", "split_hash", "authorized"}
    exposed = {parameter.name for action in ACTIONS for parameter in action.parameters}
    assert exposed.isdisjoint(forbidden)
    assert ACTION_BY_ID["research.notebook_export"].intentionally_omitted_flags == ("--authorized",)
    assert ACTION_BY_ID["research.paired_gate"].guard_ids == ("O46",)
    assert ACTION_BY_ID["research.selection_baseline"].guard_ids == ("O48", "R52")
    assert ACTION_BY_ID["research.selection_baseline"].intentionally_omitted_flags == ("--stamp",)
    assert ACTION_BY_ID["research.e039_selection_run"].intentionally_omitted_flags == ("--stamp",)


def test_paired_gate_verdict_keeps_the_tool_json_and_exit_code(tmp_path: Path) -> None:
    action = ACTION_BY_ID["research.paired_gate"]
    incumbent = tmp_path / "incumbent.json"
    candidate = tmp_path / "candidate.json"
    incumbent.write_text(json.dumps({"decode_mode": "same", "outcomes": {"row1": True, "row2": True}}), encoding="utf-8")
    candidate.write_text(json.dumps({"decode_mode": "same", "outcomes": {"row1": False, "row2": False}}), encoding="utf-8")
    validated = validate_parameter_values(action, {
        "incumbent": str(incumbent), "candidate": str(candidate), "json": True,
    }, TestSandbox())
    argv = build_argv_list(action, validated)
    completed = subprocess.run([sys.executable, *argv], cwd=REPOSITORY_ROOT,
                               capture_output=True, text=True, check=False)
    assert completed.returncode == 1
    verdict = json.loads(completed.stdout)
    assert verdict["status"] == "fail"
    assert verdict["selection_status"] == "fail"

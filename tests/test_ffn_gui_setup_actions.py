from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.ffn_observatory.gui.actions_setup import ACTIONS
from tools.ffn_observatory.gui.environment import TROUBLESHOOTING_CHECKS, collect_environment_report
from tools.ffn_observatory.gui.registry import build_argv_list, validate_action_definition, validate_parameter_values
from tools.ffn_observatory.gui.runners.setup_job import main as setup_job_main


class RejectingSandbox:
    def resolve_existing_path(self, value: str) -> Path:
        raise ValueError(value)

    def resolve_new_output_path(self, value: str) -> Path:
        raise ValueError(value)

    def resolve_run_directory(self, value: str) -> Path:
        raise ValueError(value)


def test_setup_registry_has_real_make_targets_and_actionable_troubleshooting() -> None:
    actions = {action.action_id: action for action in ACTIONS}
    for action in ACTIONS:
        validate_action_definition(action)
    assert {action.satisfies_capability_ids[0] for action in ACTIONS if action.action_id.startswith("setup.tests_")} == {
        "make:fast", "make:emulator", "make:browser", "make:viewer-check"
    }
    assert set(TROUBLESHOOTING_CHECKS) == {f"troubleshooting:{index:02d}" for index in range(1, 11)}
    assert "setup.install_dependencies" in actions
    assert "setup.install_chromium" in actions
    assert "setup.link_shared_assets" in actions
    cleanup = actions["setup.cleanup_generated"]
    assert cleanup.requires_confirmation
    assert "build/ffn_observatory/demo" in cleanup.confirmation_text
    coverage = json.loads((Path(__file__).parents[1] / "agent_state/ffn_gui/COVERAGE.json").read_text())
    known_ids = {item["capability_id"] for item in coverage["capabilities"]}
    assert all(capability in known_ids for action in actions.values() for capability in action.satisfies_capability_ids)


def test_cleanup_argv_only_selects_fixed_regenerable_targets() -> None:
    action = next(action for action in ACTIONS if action.action_id == "setup.cleanup_generated")
    target = "build/ffn_observatory/demo/fixture"
    values = validate_parameter_values(action, {"target": target}, RejectingSandbox())
    assert build_argv_list(action, values) == [
        "-m", "tools.ffn_observatory.gui.runners.setup_job", "cleanup", f"--target={target}"
    ]
    for rejected in ("../agent_state", "agent_state", ".git", "models/checkpoint.pt", "build/../.git", "datasets/../../etc"):
        with pytest.raises(ValueError):
            validate_parameter_values(action, {"target": rejected}, RejectingSandbox())


def test_cleanup_runner_deletes_only_fixed_target_and_rejects_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    safe_target = tmp_path / "build/ffn_observatory/demo/fixture"
    safe_target.mkdir(parents=True)
    (safe_target / "generated.txt").write_text("generated")
    monkeypatch.setattr("sys.argv", ["setup_job", "cleanup", "--target=build/ffn_observatory/demo/fixture"])
    assert setup_job_main() == 0
    assert not safe_target.exists()

    outside = tmp_path / "outside"
    outside.mkdir()
    symlink_target = tmp_path / "build/ffn_observatory/demo/run-a"
    symlink_target.parent.mkdir(parents=True, exist_ok=True)
    symlink_target.symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr("sys.argv", ["setup_job", "cleanup", "--target=build/ffn_observatory/demo/run-a"])
    with pytest.raises(SystemExit):
        setup_job_main()
    assert outside.is_dir()


def test_doctor_can_report_each_check_as_failed_with_remedy(tmp_path: Path) -> None:
    baseline = collect_environment_report(tmp_path)
    check_ids = {check["check_id"] for check in baseline["checks"]}
    assert len(check_ids) == 15
    for check_id in check_ids:
        result = collect_environment_report(tmp_path, failed_checks={check_id})
        failed = [check for check in result["checks"] if check["status"] == "failed"]
        selected = next(check for check in failed if check["check_id"] == check_id)
        assert selected["fix_text"] or selected["fix_action_id"]
        assert all(check["fix_text"] or check["fix_action_id"] for check in failed)


def test_troubleshooting_check_mapping_is_explicit() -> None:
    report = collect_environment_report(Path.cwd())
    checks = {item["check_id"]: item for item in report["checks"]}
    actions = {action.action_id: action for action in ACTIONS}
    assert len(TROUBLESHOOTING_CHECKS) == 10
    failed_report = collect_environment_report(Path.cwd(), failed_checks=set(TROUBLESHOOTING_CHECKS.values()))
    failures = {item["check_id"]: item for item in failed_report["checks"] if item["status"] == "failed"}
    for capability_id, target_id in TROUBLESHOOTING_CHECKS.items():
        if target_id in checks:
            assert failures[target_id]["fix_text"] or failures[target_id]["fix_action_id"]
        else:
            assert target_id in actions
            assert capability_id in actions[target_id].satisfies_capability_ids

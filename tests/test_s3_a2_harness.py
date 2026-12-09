"""Acceptance tests for A2 monitors, sandbox budget meter, and verification runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.ffn_observatory.research.a2_budget import SessionBudget
from tools.ffn_observatory.research.a2_monitors import evaluate_monitors
from tools.ffn_observatory.research.a2_verification import VERIFICATION_STAGES, verification_hierarchy


def test_four_monitors_trip_at_plan_boundaries() -> None:
    report = evaluate_monitors({
        "selection_delta_points": 1.0,
        "probe_delta_points": -2.0,
        "fallback_rate": 0.0501,
        "clamp_count": 0,
        "mode_only_correct_rows": 0,
        "drift_losses": {"loss_45tok": 3.859, "loss_story": 4.239},
        "consecutive_unaccepted_runs": 5,
    })
    assert report["overfit"]["tripped"] is True
    assert report["reward_hacking"]["tripped"] is True
    assert report["drift"]["tripped"] is True
    assert report["stagnation"]["tripped"] is True


def test_four_monitors_boundary_nontrips_and_unknowns() -> None:
    report = evaluate_monitors({
        "selection_delta_points": 1.0,
        "probe_delta_points": -1.99,
        "fallback_rate": 0.05,
        "clamp_count": 0,
        "mode_only_correct_rows": 0,
        "drift_losses": {"loss_45tok": 3.858, "loss_story": 4.239},
        "consecutive_unaccepted_runs": 4,
    })
    assert all(item["tripped"] is False for item in report.values())
    assert all(item["tripped"] is None for item in evaluate_monitors({}).values())


def test_budget_meter_tracks_caps_and_rejects_disallowed_or_escaped_paths(tmp_path: Path) -> None:
    budget = SessionBudget(60, 10, 2, tmp_path, started_at=100)
    budget.start_experiment(now=120)
    budget.record_compute(4)
    assert budget.snapshot(now=120)["wall_clock_seconds"] == 20
    assert budget.snapshot(now=120)["compute_used"] == 4
    assert budget.validate_write_path("experiments/E040a/hypothesis.md", experiment_id="E040a") == (
        tmp_path / "experiments/E040a/hypothesis.md"
    )
    assert budget.validate_write_path("agent_state/LOG.md").name == "LOG.md"
    with pytest.raises(RuntimeError, match="compute cap"):
        budget.record_compute(7)
    budget.start_experiment(now=120)
    with pytest.raises(RuntimeError, match="experiment count"):
        budget.start_experiment(now=120)
    for path in ("build/model.pt", "experiments/E040b/output.json", "../outside.txt"):
        with pytest.raises(ValueError):
            budget.validate_write_path(path, experiment_id="E040a")
    outside = tmp_path.parent / "outside"
    outside.mkdir()
    (tmp_path / "agent_state").mkdir()
    (tmp_path / "agent_state" / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes repository"):
        budget.validate_write_path("agent_state/escape/result.json")


def test_verification_runs_in_order_and_locks_final_eval_without_o47() -> None:
    report = verification_hierarchy({
        "unit_tests_and_golden_vectors": True,
        "selection_rows": True,
        "probe_split": True,
        "150_row_eval": True,
        "cemu": True,
    })
    assert tuple(row["stage"] for row in report) == VERIFICATION_STAGES
    assert [row["status"] for row in report] == ["passed", "passed", "passed", "locked", "vetoed"]


def test_verification_cheap_failure_vetoes_later_steps_even_with_authorization() -> None:
    report = verification_hierarchy({
        "unit_tests_and_golden_vectors": True,
        "selection_rows": False,
        "probe_split": True,
        "150_row_eval": True,
        "cemu": True,
    }, o47_authorized=True)
    assert [row["status"] for row in report] == ["passed", "failed", "vetoed", "vetoed", "vetoed"]


def test_verification_authorization_allows_ordered_final_stages() -> None:
    report = verification_hierarchy({stage: True for stage in VERIFICATION_STAGES}, o47_authorized=True)
    assert [row["status"] for row in report] == ["passed"] * len(VERIFICATION_STAGES)

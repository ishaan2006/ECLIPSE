"""Governance repairs for R86 (stop advisor), R101 (prediction scoreboard), R104 (monitors), R105 (budget meter).

Every test here encodes a gap found by the 2026-11-13 truth pass. Expected values are hand-computed or come from
git itself (commits made by the test), never from the implementation under test. [host] arithmetic only.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from tools.ffn_observatory.research.a2_budget import SessionBudget
from tools.ffn_observatory.research.a2_monitors import evaluate_monitors
from tools.ffn_observatory.research.prediction_scoreboard import (
    build_prediction_scoreboard,
    load_experiment_scoreboard,
)
from tools.ffn_observatory.research.stop_advisor import (
    ADVICE_CONTINUE,
    ADVICE_STOP_RECOMMENDED,
    HardStop,
    NoiseRule,
    advise_on_dream_rounds,
    decide_next_round,
)

NAN = float("nan")
INF = float("inf")

# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------


def _git(root: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
         "-c", "commit.gpgsign=false", *arguments],
        check=True, capture_output=True, text=True,
    )
    return completed.stdout.strip()


def _init_fixture_repository(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q", "-b", "main")


def _round(round_id: str, before: int, after: int, *, status: str = "accepted") -> dict:
    return {
        "round_id": round_id,
        "status": status,
        "failure_buckets": ["A"],
        "bucket_counts_before": {"A": before},
        "bucket_counts_after": {"A": after},
    }


NOISE_RULE = NoiseRule(minimum_rows_drop_per_bucket=3)

# ---------------------------------------------------------------------------------------------------------------------
# R104 four-monitor panel: NaN and bool inputs are unknown, trips carry baseline/threshold/window/evidence
# ---------------------------------------------------------------------------------------------------------------------

HEALTHY_METRICS = {
    "selection_delta_points": 0.0,
    "probe_delta_points": 0.0,
    "fallback_rate": 0.0,
    "clamp_count": 0,
    "mode_only_correct_rows": 0,
    "drift_losses": {"loss_45tok": 3.0, "loss_story": 4.0},
    "consecutive_unaccepted_runs": 0,
}


def test_r104_nan_fallback_rate_is_unknown_not_healthy() -> None:
    report = evaluate_monitors({**HEALTHY_METRICS, "fallback_rate": NAN})
    assert report["reward_hacking"]["tripped"] is None


def test_r104_nan_selection_delta_is_unknown_not_healthy() -> None:
    report = evaluate_monitors({**HEALTHY_METRICS, "selection_delta_points": NAN, "probe_delta_points": -5.0})
    assert report["overfit"]["tripped"] is None


def test_r104_nan_drift_loss_is_unknown_not_healthy() -> None:
    report = evaluate_monitors({**HEALTHY_METRICS, "drift_losses": {"loss_45tok": NAN, "loss_story": 4.0}})
    assert report["drift"]["tripped"] is None


def test_r104_infinite_fallback_rate_is_malformed_so_unknown_not_a_trip() -> None:
    report = evaluate_monitors({**HEALTHY_METRICS, "fallback_rate": INF})
    assert report["reward_hacking"]["tripped"] is None
    assert report["reward_hacking"]["missing_inputs"] == ["fallback_rate"]


def test_r104_boolean_clamp_count_is_unknown_not_a_count() -> None:
    report = evaluate_monitors({**HEALTHY_METRICS, "clamp_count": True})
    assert report["reward_hacking"]["tripped"] is None


def test_r104_boolean_run_count_is_unknown_not_zero() -> None:
    report = evaluate_monitors({**HEALTHY_METRICS, "consecutive_unaccepted_runs": False})
    assert report["stagnation"]["tripped"] is None


def test_r104_real_zero_is_healthy_while_missing_is_unknown() -> None:
    zeros = evaluate_monitors(HEALTHY_METRICS)
    missing = evaluate_monitors({key: value for key, value in HEALTHY_METRICS.items() if key != "fallback_rate"})
    assert zeros["reward_hacking"]["tripped"] is False
    assert missing["reward_hacking"]["tripped"] is None


def test_r104_trip_reports_baseline_threshold_window_and_evidence() -> None:
    report = evaluate_monitors({**HEALTHY_METRICS, "consecutive_unaccepted_runs": 5})
    stagnation = report["stagnation"]
    assert stagnation["tripped"] is True
    assert stagnation["threshold"] == {"consecutive_unaccepted_runs_at_least": 5}
    assert stagnation["window"] == "5 consecutive experiment runs with no accepted result"
    assert stagnation["evidence"] == {"consecutive_unaccepted_runs": 5}
    assert stagnation["baseline"]
    drift = evaluate_monitors({**HEALTHY_METRICS, "drift_losses": {"loss_45tok": 3.9, "loss_story": 4.0}})["drift"]
    assert drift["tripped"] is True
    assert drift["threshold"] == {"loss_45tok": 3.858, "loss_story": 4.239}
    assert drift["evidence"] == {"loss_45tok": 3.9, "loss_story": 4.0}


def test_r104_unknown_result_names_the_missing_inputs() -> None:
    unknown = evaluate_monitors({})["overfit"]
    assert unknown["tripped"] is None
    assert set(unknown["missing_inputs"]) == {"selection_delta_points", "probe_delta_points"}


# ---------------------------------------------------------------------------------------------------------------------
# R105 sandbox budget meter: wall clock enforced at start, unmeasured compute is unknown, CPU/GPU split, no double count
# ---------------------------------------------------------------------------------------------------------------------


def test_r105_wall_clock_cap_stops_new_experiments_and_counts_the_refusal(tmp_path: Path) -> None:
    budget = SessionBudget(60, 10, 5, tmp_path, started_at=100)
    with pytest.raises(RuntimeError, match="wall-clock"):
        budget.start_experiment(now=161)
    assert budget.experiments_started == 0
    assert budget.snapshot(now=161)["experiments_exceeded"] is True


def test_r105_experiments_exceeded_is_false_until_a_refused_attempt(tmp_path: Path) -> None:
    budget = SessionBudget(60, 10, 1, tmp_path, started_at=0)
    budget.start_experiment(now=1)
    assert budget.snapshot(now=2)["experiments_exceeded"] is False
    with pytest.raises(RuntimeError, match="experiment count"):
        budget.start_experiment(now=2)
    assert budget.snapshot(now=2)["experiments_exceeded"] is True
    assert budget.snapshot(now=2)["experiments_started"] == 1


def test_r105_unmeasured_compute_is_unknown_not_zero(tmp_path: Path) -> None:
    budget = SessionBudget(60, 10, 2, tmp_path, started_at=0)
    snapshot = budget.snapshot(now=1)
    assert snapshot["compute_used"] is None
    assert snapshot["compute_exceeded"] is None
    assert snapshot["compute_used_by_device"] == {"cpu": None, "gpu": None}


def test_r105_cpu_and_gpu_seconds_are_split_and_unmeasured_device_stays_unknown(tmp_path: Path) -> None:
    budget = SessionBudget(60, 10, 2, tmp_path, started_at=0)
    budget.record_compute(2.5, device="gpu")
    snapshot = budget.snapshot(now=1)
    assert snapshot["compute_used_by_device"] == {"cpu": None, "gpu": 2.5}
    assert snapshot["compute_used"] == 2.5


def test_r105_unknown_device_is_refused(tmp_path: Path) -> None:
    budget = SessionBudget(60, 10, 2, tmp_path, started_at=0)
    with pytest.raises(ValueError, match="device"):
        budget.record_compute(1.0, device="mps")


def test_r105_nested_job_is_not_double_counted(tmp_path: Path) -> None:
    budget = SessionBudget(60, 100, 2, tmp_path, started_at=0)
    budget.record_compute(10.0, device="cpu", job_id="outer")
    budget.record_compute(4.0, device="cpu", job_id="inner", parent_job_id="outer")
    snapshot = budget.snapshot(now=1)
    assert snapshot["compute_used"] == 10.0
    assert snapshot["nested_jobs_excluded"] == 1


def test_r105_repeated_job_id_is_refused_instead_of_counted_twice(tmp_path: Path) -> None:
    budget = SessionBudget(60, 100, 2, tmp_path, started_at=0)
    budget.record_compute(3.0, device="cpu", job_id="job-a")
    with pytest.raises(ValueError, match="already recorded"):
        budget.record_compute(3.0, device="cpu", job_id="job-a")
    assert budget.snapshot(now=1)["compute_used"] == 3.0


def test_r105_nested_job_needs_a_recorded_top_level_parent(tmp_path: Path) -> None:
    budget = SessionBudget(60, 100, 2, tmp_path, started_at=0)
    with pytest.raises(ValueError, match="parent"):
        budget.record_compute(1.0, device="cpu", job_id="child", parent_job_id="missing")


def test_r105_exceeding_the_compute_cap_stops_new_work_and_keeps_committed_totals(tmp_path: Path) -> None:
    budget = SessionBudget(60, 10, 2, tmp_path, started_at=0)
    budget.record_compute(8.0, device="cpu")
    with pytest.raises(RuntimeError, match="compute cap"):
        budget.record_compute(3.0, device="gpu")
    snapshot = budget.snapshot(now=1)
    assert snapshot["compute_used"] == 8.0
    assert snapshot["compute_used_by_device"]["gpu"] is None


def test_r105_monetary_cost_is_reported_unknown_not_zero(tmp_path: Path) -> None:
    snapshot = SessionBudget(60, 10, 2, tmp_path, started_at=0).snapshot(now=1)
    assert snapshot["estimated_cost_usd"] is None


# ---------------------------------------------------------------------------------------------------------------------
# R86 stop advisor: a hard stop always wins over advice; advice reasons state the measured drop
# ---------------------------------------------------------------------------------------------------------------------


def test_r86_hard_stop_overrides_continue_advice() -> None:
    advice = advise_on_dream_rounds([_round("R1", 40, 30), _round("R2", 30, 20)], NOISE_RULE)
    assert advice.advice == ADVICE_CONTINUE
    decision = decide_next_round(advice, HardStop(reason="session wall-clock cap reached"))
    assert decision.decision == "stop"
    assert any("session wall-clock cap reached" in reason for reason in decision.reasons)
    assert decision.advice_overridden_by_hard_stop is True


def test_r86_without_hard_stop_continue_advice_continues() -> None:
    advice = advise_on_dream_rounds([_round("R1", 40, 30)], NOISE_RULE)
    decision = decide_next_round(advice, None)
    assert decision.decision == "continue"
    assert decision.advice_overridden_by_hard_stop is False


def test_r86_stop_advice_without_hard_stop_is_still_a_stop_recommendation() -> None:
    advice = advise_on_dream_rounds([_round("R1", 40, 40)], NOISE_RULE)
    decision = decide_next_round(advice, None)
    assert advice.advice == ADVICE_STOP_RECOMMENDED
    assert decision.decision == "stop"


def test_r86_hard_stop_reason_must_be_text() -> None:
    with pytest.raises(ValueError, match="reason"):
        HardStop(reason="")


def test_r86_no_gain_reason_states_the_largest_measured_drop() -> None:
    advice = advise_on_dream_rounds([_round("R1", before=40, after=39)], NOISE_RULE)
    reason = advice.reasons[0]
    assert "R1" in reason and "no bucket gain" in reason
    assert "largest failure-bucket drop was 1 row" in reason
    assert "minimum drop 3" in reason
    assert advice.round_flags[0].largest_bucket_drop_rows == 1


def test_r86_round_with_no_declared_buckets_has_unknown_drop_not_zero() -> None:
    no_buckets = {"round_id": "R9", "status": "accepted", "failure_buckets": [],
                  "bucket_counts_before": {}, "bucket_counts_after": {}}
    advice = advise_on_dream_rounds([no_buckets], NOISE_RULE)
    assert advice.round_flags[0].largest_bucket_drop_rows is None
    assert "no failure buckets declared" in advice.reasons[0]


# ---------------------------------------------------------------------------------------------------------------------
# R101 prediction scoreboard: committed predictions verified against git; observed values linked to artifacts
# ---------------------------------------------------------------------------------------------------------------------


def _prediction(prediction_id: str, experiment_id: str, low: float, high: float) -> dict:
    return {
        "prediction_id": prediction_id,
        "experiment_id": experiment_id,
        "metric": "rows",
        "predicted_low": low,
        "predicted_high": high,
        "committed_commit": "a" * 40,
    }


def test_r101_nan_observation_is_inconclusive_not_a_miss() -> None:
    scoreboard = build_prediction_scoreboard(
        [_prediction("P1", "E1", 5.0, 12.0)],
        {"E1": {"status": "complete", "metrics": {"rows": NAN}}},
    )
    assert scoreboard["rows"][0]["status"] == "inconclusive"
    assert scoreboard["summary"]["hit_rate"] is None


def test_r101_unverified_commitment_is_kept_and_excluded_from_hit_rate() -> None:
    scoreboard = build_prediction_scoreboard(
        [_prediction("P1", "E1", 5.0, 12.0), _prediction("P2", "E2", 5.0, 12.0)],
        {
            "E1": {"status": "complete", "metrics": {"rows": 8}},
            "E2": {"status": "complete", "metrics": {"rows": 8}},
        },
        commitment_failures={"E2": "prediction was edited after its results"},
    )
    statuses = {row["prediction_id"]: row["status"] for row in scoreboard["rows"]}
    assert statuses == {"P1": "hit", "P2": "unverified_commitment"}
    assert scoreboard["summary"]["hit_rate"] == 1.0
    assert scoreboard["rows"][1]["reason"] == "prediction was edited after its results"


def test_r101_observed_value_carries_its_artifact_link() -> None:
    artifact = {"path": "experiments/E1/results.csv", "sha256": "0" * 64, "metric": "rows"}
    scoreboard = build_prediction_scoreboard(
        [_prediction("P1", "E1", 5.0, 12.0)],
        {"E1": {"status": "complete", "metrics": {"rows": 8}, "artifacts": {"rows": artifact}}},
    )
    assert scoreboard["rows"][0]["observed_artifact"] == artifact


def _fixture_experiment(root: Path, *, hypothesis_text: str, results_text: str) -> Path:
    folder = root / "experiments" / "E777_fixture"
    folder.mkdir(parents=True)
    (folder / "hypothesis.md").write_text(hypothesis_text, encoding="utf-8")
    (folder / "results.csv").write_text(results_text, encoding="utf-8")
    return folder


def _scoreboard_row(scoreboard: dict) -> dict:
    assert len(scoreboard["rows"]) == 1
    return scoreboard["rows"][0]


def test_r101_predictions_committed_before_results_are_verified_and_linked(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _init_fixture_repository(root)
    folder = _fixture_experiment(
        root, hypothesis_text="[mine] Prediction: gain 5 to 12 rows.\n", results_text="metric,value\nrows,8\n"
    )
    _git(root, "add", "experiments/E777_fixture/hypothesis.md")
    _git(root, "commit", "-q", "-m", "E777: hypothesis")
    _git(root, "add", "experiments/E777_fixture/results.csv")
    _git(root, "commit", "-q", "-m", "E777: results")
    row = _scoreboard_row(load_experiment_scoreboard(root))
    assert row["status"] == "hit"
    assert row["observed_value"] == 8
    expected_sha256 = hashlib.sha256((folder / "results.csv").read_bytes()).hexdigest()
    assert row["observed_artifact"] == {
        "path": "experiments/E777_fixture/results.csv",
        "sha256": expected_sha256,
        "metric": "rows",
    }


def test_r101_uncommitted_hypothesis_is_unverified_even_with_a_hit(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _init_fixture_repository(root)
    _fixture_experiment(root, hypothesis_text="[mine] Prediction: gain 5 to 12 rows.\n",
                        results_text="metric,value\nrows,8\n")
    row = _scoreboard_row(load_experiment_scoreboard(root))
    assert row["status"] == "unverified_commitment"
    assert row["observed_value"] is None


def test_r101_hypothesis_edited_after_commit_is_unverified(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _init_fixture_repository(root)
    folder = _fixture_experiment(root, hypothesis_text="[mine] Prediction: gain 5 to 12 rows.\n",
                                 results_text="metric,value\nrows,8\n")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "E777: hypothesis and results")
    (folder / "hypothesis.md").write_text("[mine] Prediction: gain 0 to 1 rows.\n", encoding="utf-8")
    row = _scoreboard_row(load_experiment_scoreboard(root))
    assert row["status"] == "unverified_commitment"
    assert "edited after commit" in row["reason"]


def test_r101_prediction_committed_together_with_results_is_not_proven_to_precede_them(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _init_fixture_repository(root)
    _fixture_experiment(root, hypothesis_text="[mine] Prediction: gain 5 to 12 rows.\n",
                        results_text="metric,value\nrows,8\n")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "E777: hypothesis and results together")
    row = _scoreboard_row(load_experiment_scoreboard(root))
    assert row["status"] == "unverified_commitment"


def test_r101_prediction_moved_after_results_commit_is_unverified(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _init_fixture_repository(root)
    folder = _fixture_experiment(root, hypothesis_text="[mine] Prediction: gain 5 to 12 rows.\n",
                                 results_text="metric,value\nrows,8\n")
    _git(root, "add", "experiments/E777_fixture/results.csv")
    _git(root, "commit", "-q", "-m", "E777: results first")
    (folder / "hypothesis.md").write_text("[mine] Prediction: gain 5 to 12 rows.\n[mine] note\n", encoding="utf-8")
    _git(root, "add", "experiments/E777_fixture/hypothesis.md")
    _git(root, "commit", "-q", "-m", "E777: hypothesis after results")
    row = _scoreboard_row(load_experiment_scoreboard(root))
    assert row["status"] == "unverified_commitment"
    assert "not an ancestor" in row["reason"]


def test_r101_working_tree_literal_is_never_a_commit(tmp_path: Path) -> None:
    _fixture_experiment(tmp_path, hypothesis_text="[mine] Prediction: gain 5 to 12 rows.\n",
                        results_text="metric,value\nrows,8\n")
    row = _scoreboard_row(load_experiment_scoreboard(tmp_path))
    assert row["status"] == "unverified_commitment"
    assert row["status"] != "hit"


def test_r101_json_results_are_linked_to_their_file_even_when_unverified(tmp_path: Path) -> None:
    folder = tmp_path / "experiments" / "E778_json"
    folder.mkdir(parents=True)
    (folder / "hypothesis.md").write_text("[mine] Prediction: gain 5 to 12 rows.\n", encoding="utf-8")
    (folder / "results.json").write_text(json.dumps({"status": "complete", "metrics": {"rows": 8}}), encoding="utf-8")
    row = _scoreboard_row(load_experiment_scoreboard(tmp_path))
    assert row["status"] == "unverified_commitment"
    assert row["observed_value"] is None
    assert row["observed_artifact"]["path"] == "experiments/E778_json/results.json"
    assert row["observed_artifact"]["metric"] == "rows"

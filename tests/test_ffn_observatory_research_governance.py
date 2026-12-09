"""Paired selection gate (R46), final no-regression checks (R46), and hypothesis stamping (R48)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tools.ffn_observatory.research.gates import (
    GATE_FAIL,
    GATE_PASS,
    GATE_PENDING,
    SelectionGateProtocol,
    evaluate_final_no_regression,
    evaluate_paired_selection_gate,
    one_sided_exact_sign_test_p_value,
)
from tools.ffn_observatory.research.hypotheses import (
    ABSENT,
    CHANGED,
    COMMITTED_MATCHING,
    UNCOMMITTED,
    HypothesisNotCommittedError,
    check_hypothesis_stamp,
    require_committed_hypothesis,
)


def test_exact_sign_test_known_binomial_values() -> None:
    assert one_sided_exact_sign_test_p_value(0, 0) == 1.0
    assert one_sided_exact_sign_test_p_value(5, 0) == pytest.approx(1 / 32)
    assert one_sided_exact_sign_test_p_value(4, 0) == pytest.approx(1 / 16)
    assert one_sided_exact_sign_test_p_value(3, 2) == pytest.approx(1 / 2)
    assert one_sided_exact_sign_test_p_value(0, 5) == pytest.approx(1.0)


def _outcomes(wins: int, losses: int, neutral: int = 0) -> tuple[dict, dict]:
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
    return incumbent, candidate


def test_five_net_wins_with_exact_sign_test_passes_the_selection_gate() -> None:
    incumbent, candidate = _outcomes(wins=5, losses=0, neutral=20)
    result = evaluate_paired_selection_gate(
        incumbent, candidate, incumbent_mode="injection-off", candidate_mode="injection-off"
    )
    assert result.status == GATE_PASS
    assert (result.wins_b, result.losses_c, result.net_gain_rows) == (5, 0, 5)
    assert result.one_sided_p_value == pytest.approx(1 / 32)


def test_four_net_wins_fail_the_threshold_even_with_low_p_value() -> None:
    incumbent, candidate = _outcomes(wins=4, losses=0)
    result = evaluate_paired_selection_gate(
        incumbent, candidate, incumbent_mode="m", candidate_mode="m"
    )
    assert result.status == GATE_FAIL
    assert result.net_gain_rows == 4


def test_net_gain_meeting_threshold_but_high_p_value_fails() -> None:
    incumbent, candidate = _outcomes(wins=9, losses=4)
    result = evaluate_paired_selection_gate(
        incumbent, candidate, incumbent_mode="m", candidate_mode="m"
    )
    assert result.net_gain_rows == 5
    assert result.one_sided_p_value > 0.1
    assert result.status == GATE_FAIL


def test_zero_discordance_is_a_failure_not_an_error() -> None:
    incumbent, candidate = _outcomes(wins=0, losses=0, neutral=10)
    result = evaluate_paired_selection_gate(incumbent, candidate, incumbent_mode="m", candidate_mode="m")
    assert result.status == GATE_FAIL
    assert result.one_sided_p_value == 1.0


def test_unscored_row_makes_the_gate_pending_never_passing() -> None:
    incumbent, candidate = _outcomes(wins=6, losses=0)
    candidate["r000"] = None
    result = evaluate_paired_selection_gate(incumbent, candidate, incumbent_mode="m", candidate_mode="m")
    assert result.status == GATE_PENDING
    assert result.unscored_row_ids == ("r000",)


def test_mismatched_rows_and_modes_are_errors() -> None:
    incumbent, candidate = _outcomes(wins=2, losses=0)
    candidate.pop("r000")
    with pytest.raises(ValueError, match="row sets differ"):
        evaluate_paired_selection_gate(incumbent, candidate, incumbent_mode="m", candidate_mode="m")
    full_inc, full_cand = _outcomes(wins=2, losses=0)
    with pytest.raises(ValueError, match="decode modes differ"):
        evaluate_paired_selection_gate(full_inc, full_cand, incumbent_mode="a", candidate_mode="b")


def test_threshold_is_configurable_and_versioned() -> None:
    incumbent, candidate = _outcomes(wins=3, losses=0)
    # p = 1/8 for three wins, so the p threshold must also be relaxed for this configured protocol.
    protocol = SelectionGateProtocol(
        protocol_version="test-v2", minimum_net_gain_rows=3, maximum_one_sided_p_value=0.2
    )
    result = evaluate_paired_selection_gate(
        incumbent, candidate, incumbent_mode="m", candidate_mode="m", protocol=protocol
    )
    assert result.status == GATE_PASS
    assert result.protocol_version == "test-v2"


def test_final_no_regression_boundaries_and_missing_metrics() -> None:
    assert evaluate_final_no_regression({"45_token_loss": 3.858, "story_loss": 4.239, "syntax_rate": 0.98}) == {
        "45_token_loss": GATE_PASS,
        "story_loss": GATE_PASS,
        "syntax_rate": GATE_PASS,
    }
    outcome = evaluate_final_no_regression({"45_token_loss": 3.8581, "story_loss": None, "syntax_rate": 0.979})
    assert outcome == {"45_token_loss": GATE_FAIL, "story_loss": GATE_PENDING, "syntax_rate": GATE_FAIL}
    nan_outcome = evaluate_final_no_regression({"45_token_loss": float("nan")})
    assert nan_outcome["45_token_loss"] == GATE_FAIL


def _git(repository: Path, *arguments: str) -> None:
    subprocess.run(
        ["git", "-C", str(repository), "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *arguments],
        check=True,
        capture_output=True,
    )


def test_hypothesis_stamp_states_across_commit_and_edit(tmp_path) -> None:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "base")
    hypothesis = tmp_path / "hypothesis.md"

    assert check_hypothesis_stamp(tmp_path, "hypothesis.md").status == ABSENT

    hypothesis.write_text("prediction: b-c >= 5\n")
    assert check_hypothesis_stamp(tmp_path, "hypothesis.md").status == UNCOMMITTED
    with pytest.raises(HypothesisNotCommittedError):
        require_committed_hypothesis(tmp_path, "hypothesis.md")

    _git(tmp_path, "add", "hypothesis.md")
    _git(tmp_path, "commit", "-q", "-m", "hypothesis")
    committed = check_hypothesis_stamp(tmp_path, "hypothesis.md")
    assert committed.status == COMMITTED_MATCHING
    assert committed.committed_blob_sha == committed.working_blob_sha
    assert require_committed_hypothesis(tmp_path, "hypothesis.md").head_commit == committed.head_commit

    hypothesis.write_text("prediction: changed after commit\n")
    assert check_hypothesis_stamp(tmp_path, "hypothesis.md").status == CHANGED
    with pytest.raises(HypothesisNotCommittedError):
        require_committed_hypothesis(tmp_path, "hypothesis.md")


def test_hypothesis_path_must_be_repository_relative(tmp_path) -> None:
    _git(tmp_path, "init", "-q")
    with pytest.raises(ValueError, match="repository-relative"):
        check_hypothesis_stamp(tmp_path, "../outside.md")

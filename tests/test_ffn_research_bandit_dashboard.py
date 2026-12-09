import pytest

from tools.ffn_observatory.research.bandit_dashboard import format_table, summarize_arms


def row(arm, status="completed", **extra):
    return {"arm_id": arm, "status": status, "prior": 0.5, "reward_metric_version": "gain-v1",
            "scoring_version": "puct-v1", **extra}


def test_hand_computed_arm_counts_wilson_and_puct():
    result = summarize_arms([row("a", reward=1, win=True), row("a", reward=0, win=False),
                             row("b", reward=0.5, win=True)], exploration_coefficient=2)
    a, b = result["arms"]
    assert (a["tries"], a["wins"], a["win_rate"], a["mean_reward"]) == (2, 1, 0.5, 0.5)
    assert a["win_rate_interval_95"] == pytest.approx([0.094531, 0.905469], abs=1e-5)
    assert a["puct_score"] == pytest.approx(0.5 + 2 * 0.5 * 3**0.5 / 3)
    assert b["puct_score"] == pytest.approx(0.5 + 2 * 0.5 * 3**0.5 / 2)
    assert "95% WILSON" in format_table(result)


def test_censored_runs_do_not_become_losses_and_zero_tries_stays_null():
    result = summarize_arms([row("a", reward=0, win=False), row("fresh", "running"),
                             row("broken", "failed")], exploration_coefficient=1.25)
    fresh, broken = result["arms"][1:]
    assert result["censored_runs"] == {"failed": 1, "running": 1}
    assert fresh["tries"] == broken["tries"] == fresh["wins"] == broken["wins"] == 0
    assert fresh["win_rate"] is None and fresh["win_rate_interval_95"] is None
    assert fresh["mean_reward"] is None
    assert "null" in format_table(result)


def test_version_mix_is_refused_even_if_one_record_is_censored():
    with pytest.raises(ValueError, match="mixed reward/scoring versions"):
        summarize_arms([row("a", reward=1, win=True),
                        row("a", "failed", scoring_version="puct-v2")], exploration_coefficient=1)


def test_invalid_completed_win_and_prior_fail_loudly():
    with pytest.raises(TypeError, match="boolean win"):
        summarize_arms([row("a", reward=0, win=0)], exploration_coefficient=1)
    with pytest.raises(ValueError, match="prior"):
        summarize_arms([row("a", prior=-0.1, reward=0, win=False)], exploration_coefficient=1)

"""R94/R95 tests use tiny synthetic paths and independent hand calculations. [host]"""

from __future__ import annotations

import pytest

from tools.ffn_observatory.research.dust import estimate_dust_cost, trace_dust_rewards


def test_r94_cost_estimator_measures_declared_updates_and_labels_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter([10.0, 12.0, 20.0, 24.0])
    monkeypatch.setattr("tools.ffn_observatory.research.dust.perf_counter", lambda: next(ticks))
    calls = 0

    def update() -> None:
        nonlocal calls
        calls += 1

    synchronized: list[bool] = []
    report = estimate_dust_cost(
        update,
        population_size=4,
        tokens_per_update=5,
        iterations=3,
        evaluation_tokens=10,
        warmup_updates=1,
        measured_updates=2,
        synchronize=lambda: synchronized.append(True),
    )

    # Warmup is excluded. Timed updates are 2 s and 4 s; the independently expected mean is 3 s.
    assert calls == 3
    assert len(synchronized) == 4
    assert report.measured_update_seconds == (2.0, 4.0)
    assert report.mean_update_seconds == 3.0
    assert report.sample_sd_update_seconds == pytest.approx(2**0.5)
    assert report.estimated_update_work_seconds == 9.0
    # Inferred evaluation rate is 3/(4*5)=0.15 s/token; 10 eval tokens cost 1.5 estimated seconds.
    assert report.estimated_evaluation_seconds == 1.5
    assert report.estimated_total_seconds == 10.5
    assert report.label == "[host]"
    assert report.estimate_label == "[ESTIMATE]"


def test_r94_estimate_uses_explicit_evaluation_cost_and_rejects_bad_workload() -> None:
    ticks = iter([0.0, 2.0])
    from tools.ffn_observatory.research import dust

    old_counter = dust.perf_counter
    dust.perf_counter = lambda: next(ticks)
    try:
        report = estimate_dust_cost(
            lambda: None,
            population_size=2,
            tokens_per_update=3,
            iterations=4,
            evaluation_tokens=5,
            warmup_updates=0,
            measured_updates=1,
            evaluation_seconds_per_token=0.25,
        )
    finally:
        dust.perf_counter = old_counter
    assert report.estimated_update_work_seconds == 8.0
    assert report.estimated_evaluation_seconds == 1.25
    assert report.estimated_total_seconds == 9.25
    with pytest.raises(ValueError, match="population_size"):
        estimate_dust_cost(lambda: None, population_size=0, tokens_per_update=1, iterations=1, evaluation_tokens=0)


def test_r95_equal_weights_have_hand_computed_ess_and_zero_variance_is_explicit() -> None:
    trace = trace_dust_rewards(
        "pop-1",
        ["p1", "p2", "p3"],
        ["t1", "t2"],
        [[0, 2], [4, 6], [8, 10]],
        baseline=3,
        weights=[1, 1, 1],
    )
    assert trace.centered_rewards == ((-3.0, -1.0), (1.0, 3.0), (5.0, 7.0))
    # Population rewards are 0,2,4,6,8,10: mean 5 and variance 35/3.
    assert trace.reward_variance == pytest.approx(35 / 3)
    assert trace.variance_status == "defined"
    assert trace.effective_sample_size == 3.0
    assert trace.effective_sample_size_status == "defined"

    constant = trace_dust_rewards("pop-2", ["p1", "p2"], ["tok"], [[0], [0]], baseline=0, weights=[0, 0])
    assert constant.rewards == ((0.0,), (0.0,))  # observed zero is preserved
    assert constant.reward_variance == 0.0
    assert constant.variance_status == "zero_variance"
    assert constant.effective_sample_size is None
    assert constant.effective_sample_size_status == "undefined_zero_weight_mass"


def test_r95_missing_reward_and_missing_weight_remain_distinct_from_zero() -> None:
    trace = trace_dust_rewards(
        "pop",
        ["p1", "p2", "p3"],
        ["tok"],
        [[None], [0], [2]],
        baseline=1,
        weights=[None, 0, 2],
    )
    assert trace.rewards == ((None,), (0.0,), (2.0,))
    assert trace.centered_rewards == ((None,), (-1.0,), (1.0,))
    assert trace.weights == (None, 0.0, 2.0)
    assert trace.effective_sample_size == 1.0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"weights": [1, -1], "per_token_rewards": [[1], [2]]}, "nonnegative"),
        ({"weights": [1], "per_token_rewards": [[1], [2]]}, "weights must match"),
        ({"weights": [1, 1], "per_token_rewards": [[1], [float("nan")]]}, "finite numbers"),
    ],
)
def test_r95_invalid_or_signed_weights_and_nonfinite_rewards_fail_loudly(kwargs, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        trace_dust_rewards(
            "pop",
            ["p1", "p2"],
            ["tok"],
            kwargs["per_token_rewards"],
            baseline=0,
            weights=kwargs["weights"],
        )

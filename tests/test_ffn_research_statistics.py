"""Tests for R116 (paired bootstrap), R117 (paired power) and R120 (effect-size view). [host]

Independent references: brute-force enumeration over row outcomes, closed-form values, hand-computed toy tables,
and a normal approximation written out here. Synthetic fixtures only; no protected or selection evaluation data.
"""

from __future__ import annotations

import itertools
import json
import math
from fractions import Fraction
from statistics import NormalDist

import pytest

from tools.ffn_observatory.research import statistics as stats
from tools.ffn_observatory.research.gates import one_sided_exact_sign_test_p_value
from tools.ffn_observatory.research.noise_floor import summarize_noise_floor


def _row(row_id, bucket, incumbent, candidate, cluster_id=None):
    return stats.PairedRow(row_id=row_id, bucket=bucket, cluster_id=cluster_id, incumbent=incumbent, candidate=candidate)


# ----------------------------------------------------------------------------------------------------------------------
# R116: paired bucket bootstrap
# ----------------------------------------------------------------------------------------------------------------------


def test_r116_hand_computed_bucket_counts_and_accuracies() -> None:
    rows = [
        _row("r1", "a", True, True),
        _row("r2", "a", False, True),  # wrong -> right
        _row("r3", "a", True, False),  # right -> wrong
        _row("r4", "a", False, False),
        _row("r5", "b", False, True),
        _row("r6", "b", False, True),
    ]
    report = stats.paired_bucket_bootstrap_intervals(rows, resamples=40, minimum_units_per_bucket=1)
    bucket_a = report["buckets"]["a"]
    assert bucket_a["rows_scored"] == 4
    assert (bucket_a["wins_b"], bucket_a["losses_c"]) == (1, 1)
    assert bucket_a["candidate_accuracy"] == 0.5
    assert bucket_a["incumbent_accuracy"] == 0.5
    assert bucket_a["paired_change_pp"] == 0.0
    bucket_b = report["buckets"]["b"]
    assert bucket_b["candidate_accuracy"] == 1.0
    assert bucket_b["paired_change_pp"] == 100.0
    assert report["overall"]["rows_scored"] == 6
    assert report["overall"]["wins_b"] == 3 and report["overall"]["losses_c"] == 1


def test_r116_is_deterministic_by_seed_and_seed_changes_the_interval() -> None:
    rows = [_row(f"r{index}", "all", index % 3 == 0, index % 2 == 0) for index in range(60)]
    first = stats.paired_bucket_bootstrap_intervals(rows, resamples=300, seed=5)
    second = stats.paired_bucket_bootstrap_intervals(rows, resamples=300, seed=5)
    other = stats.paired_bucket_bootstrap_intervals(rows, resamples=300, seed=6)
    assert first == second
    assert first["buckets"]["all"]["paired_change_pp_interval"] != other["buckets"]["all"]["paired_change_pp_interval"]


def test_r116_identical_models_give_exact_zero_change_interval_while_accuracy_varies() -> None:
    # Pairing is retained: candidate == incumbent everywhere, so the change is exactly zero with a degenerate interval,
    # even though the unpaired accuracy has a real spread across seeds of rows.
    rows = [_row(f"r{index}", "all", index % 4 != 0, index % 4 != 0) for index in range(40)]
    report = stats.paired_bucket_bootstrap_intervals(rows, resamples=200, minimum_units_per_bucket=1)
    bucket = report["buckets"]["all"]
    assert bucket["paired_change_pp"] == 0.0
    assert bucket["paired_change_pp_interval"] == [0.0, 0.0]
    assert bucket["candidate_accuracy_interval"][0] < bucket["candidate_accuracy_interval"][1]


def test_r116_constant_all_gain_bucket_has_degenerate_interval_at_the_point_value() -> None:
    rows = [_row(f"r{index}", "gain", False, True) for index in range(12)]
    bucket = stats.paired_bucket_bootstrap_intervals(rows, resamples=50)["buckets"]["gain"]
    assert bucket["status"] == stats.STATUS_DEFINED
    assert bucket["paired_change_pp"] == 100.0
    assert bucket["paired_change_pp_interval"] == [100.0, 100.0]


def test_r116_all_null_bucket_is_undefined_denominator_not_zero() -> None:
    rows = [_row("ok", "scored", True, True), _row("n1", "empty", True, None), _row("n2", "empty", None, False)]
    bucket = stats.paired_bucket_bootstrap_intervals(rows, resamples=20, minimum_units_per_bucket=1)["buckets"]["empty"]
    assert bucket["status"] == stats.STATUS_UNDEFINED_DENOMINATOR
    assert bucket["rows_scored"] == 0
    assert bucket["rows_unscored"] == 2
    assert bucket["candidate_accuracy"] is None
    assert bucket["paired_change_pp"] is None
    assert bucket["paired_change_pp_interval"] is None


def test_r116_real_zero_bucket_is_a_defined_zero_not_a_missing_value() -> None:
    rows = [_row("w1", "always_wrong", True, False), _row("w2", "always_wrong", True, False)]
    bucket = stats.paired_bucket_bootstrap_intervals(rows, resamples=20, minimum_units_per_bucket=1)["buckets"][
        "always_wrong"
    ]
    assert bucket["status"] == stats.STATUS_DEFINED
    assert bucket["candidate_accuracy"] == 0.0
    assert bucket["paired_change_pp"] == -100.0


def test_r116_rows_without_bucket_stay_in_overall_and_never_become_a_bucket_named_none() -> None:
    rows = [_row("a", "x", True, True), _row("b", None, False, True), _row("c", None, True, False)]
    report = stats.paired_bucket_bootstrap_intervals(rows, resamples=20, minimum_units_per_bucket=1)
    assert list(report["buckets"]) == ["x"]
    assert report["rows_unassigned_bucket"] == 2
    assert report["overall"]["rows_total"] == 3
    assert report["overall"]["rows_scored"] == 3


def test_r116_small_bucket_withholds_interval_but_keeps_point_estimate() -> None:
    rows = [_row(f"r{index}", "tiny", False, True) for index in range(3)]
    bucket = stats.paired_bucket_bootstrap_intervals(rows, resamples=30)["buckets"]["tiny"]
    assert bucket["status"] == stats.STATUS_INSUFFICIENT_COVERAGE
    assert bucket["paired_change_pp"] == 100.0
    assert bucket["paired_change_pp_interval"] is None
    assert bucket["candidate_accuracy_interval"] is None


def test_r116_row_interval_is_narrower_than_cluster_interval_on_correlated_fixture() -> None:
    # 40 families of 5 identical rows. Family k is a gain when k is even, and no change otherwise. Row resampling
    # treats the 200 rows as independent, so it understates the uncertainty that the 40 families carry.
    rows = []
    for family in range(40):
        gain = family % 2 == 0
        for copy in range(5):
            rows.append(_row(f"f{family}_{copy}", "all", False, gain, cluster_id=f"family{family}"))
    row_report = stats.paired_bucket_bootstrap_intervals(rows, resampling_unit="row", resamples=800, seed=3)
    cluster_report = stats.paired_bucket_bootstrap_intervals(
        rows, resampling_unit="cluster", resamples=800, seed=3
    )
    row_low, row_high = row_report["buckets"]["all"]["paired_change_pp_interval"]
    cluster_low, cluster_high = cluster_report["buckets"]["all"]["paired_change_pp_interval"]
    assert cluster_report["resampling_units_with_scored_rows"] == 40
    assert row_report["resampling_units_with_scored_rows"] == 200
    assert (cluster_high - cluster_low) > 1.5 * (row_high - row_low)
    assert cluster_low < 50.0 < cluster_high  # the true family-level mean is 50 percentage points


def test_r116_numeric_values_report_mean_difference_and_no_accuracy_keys() -> None:
    rows = [_row("a", "x", 1.0, 2.0), _row("b", "x", 2.0, 2.0)]
    report = stats.paired_bucket_bootstrap_intervals(rows, resamples=20, minimum_units_per_bucket=1)
    assert report["value_kind"] == "numeric"
    assert report["buckets"]["x"]["paired_mean_difference"] == 0.5
    assert "candidate_accuracy" not in report["buckets"]["x"]


def test_r116_nonfinite_values_fail_by_default_and_are_flagged_only_on_request() -> None:
    rows = [_row("a", "x", 1.0, math.nan), _row("b", "x", 1.0, 2.0)]
    with pytest.raises(ValueError, match="nonfinite"):
        stats.paired_bucket_bootstrap_intervals(rows, resamples=10)
    flagged = stats.paired_bucket_bootstrap_intervals(rows, resamples=10, nonfinite_policy="flag")
    bucket = flagged["buckets"]["x"]
    assert bucket["status"] == stats.STATUS_NONFINITE
    assert bucket["rows_nonfinite"] == 1
    assert bucket["paired_mean_difference"] is None


@pytest.mark.parametrize(
    ("rows", "kwargs", "message"),
    [
        ([], {}, "no rows"),
        ([_row("a", "x", True, True), _row("a", "x", True, False)], {}, "duplicate row_id"),
        ([_row("a", "x", True, True)], {"resampling_unit": "cluster"}, "needs a cluster_id"),
        ([stats.PairedRow("a", "x", None, True, 1.0)], {}, "mix boolean"),
        ([_row("a", "x", True, True)], {"resampling_unit": "family"}, "resampling_unit"),
        ([_row("a", "x", True, True)], {"resamples": 0}, "resamples"),
        ([_row("a", "x", True, True)], {"confidence_percent": 100.0}, "confidence_percent"),
        ([_row("a", "x", True, True)], {"minimum_units_per_bucket": 0}, "minimum_units_per_bucket"),
    ],
)
def test_r116_rejects_invalid_inputs(rows, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        stats.paired_bucket_bootstrap_intervals(rows, **kwargs)


def test_r116_candidate_accuracy_on_numeric_values_is_not_silently_computed() -> None:
    rows = [_row("a", "x", 1.0, 2.0)]
    report = stats.paired_bucket_bootstrap_intervals(rows, resamples=10, minimum_units_per_bucket=1)
    assert "candidate_accuracy_interval" not in report["buckets"]["x"]


# ----------------------------------------------------------------------------------------------------------------------
# R117: exact sign-test rule and power
# ----------------------------------------------------------------------------------------------------------------------


def _brute_force_power(gain_pp: float, discordance: float, rows: int, alpha: float, sidedness: str, minimum: float):
    """Enumerate every outcome sequence of `rows` rows: W (wrong->right), L (right->wrong), O (agree)."""
    probability_w = (discordance + gain_pp / 100.0) / 2.0
    probability_l = (discordance - gain_pp / 100.0) / 2.0
    probability_o = 1.0 - discordance
    alpha_fraction = Fraction(alpha)
    total = 0.0
    for sequence in itertools.product("WLO", repeat=rows):
        wins = sequence.count("W")
        losses = sequence.count("L")
        probability = 1.0
        for symbol in sequence:
            probability *= {"W": probability_w, "L": probability_l, "O": probability_o}[symbol]
        if wins - losses < minimum:
            continue
        trials = wins + losses
        if trials == 0:
            continue
        if sidedness == "one_sided":
            p_value = Fraction(sum(math.comb(trials, k) for k in range(wins, trials + 1)), 2**trials)
        else:
            p_value = min(
                Fraction(1), Fraction(2 * sum(math.comb(trials, k) for k in range(min(wins, losses) + 1)), 2**trials)
            )
        if p_value < alpha_fraction:
            total += probability
    return total


@pytest.mark.parametrize("sidedness", ["one_sided", "two_sided"])
@pytest.mark.parametrize(
    ("gain_pp", "discordance", "alpha"),
    [(10.0, 0.3, 0.1), (20.0, 0.4, 0.25), (-10.0, 0.3, 0.1), (30.0, 0.3, 0.1), (0.0, 0.5, 0.25)],
)
def test_r117_exact_power_matches_brute_force_enumeration_for_small_rows(gain_pp, discordance, alpha, sidedness) -> None:
    for number_of_rows in range(1, 7):
        exact = stats.paired_power(
            expected_net_gain_percentage_points=gain_pp,
            discordance_rate=discordance,
            number_of_rows=number_of_rows,
            alpha=alpha,
            sidedness=sidedness,
            minimum_net_gain_rows=1,
        )["power"]
        brute = _brute_force_power(gain_pp, discordance, number_of_rows, alpha, sidedness, minimum=1)
        assert exact == pytest.approx(brute, abs=1e-12), (number_of_rows, sidedness)


def test_r117_power_matches_normal_approximation_for_large_rows() -> None:
    # Closed-form reference with the discordant count fixed at its mean m = N * d (the normal approximation of a sign
    # test): reject when wins >= m/2 + z*sqrt(m)/2, wins ~ Normal(m*pi, m*pi*(1-pi)).
    number_of_rows, discordance, gain_pp, alpha = 2000, 0.3, 3.0, 0.05
    m = number_of_rows * discordance
    pi = 0.5 + (gain_pp / 100.0) / (2.0 * discordance)
    z = NormalDist().inv_cdf(1.0 - alpha)
    boundary = m / 2.0 + z * math.sqrt(m) / 2.0
    approximate = 1.0 - NormalDist().cdf((boundary - 0.5 - m * pi) / math.sqrt(m * pi * (1.0 - pi)))
    exact = stats.paired_power(
        expected_net_gain_percentage_points=gain_pp,
        discordance_rate=discordance,
        number_of_rows=number_of_rows,
        alpha=alpha,
    )["power"]
    assert exact == pytest.approx(approximate, abs=0.03)


def test_r117_zero_discordance_cannot_reject_and_full_discordance_has_power_one() -> None:
    zero = stats.paired_power(
        expected_net_gain_percentage_points=0.0, discordance_rate=0.0, number_of_rows=500
    )
    assert zero["power"] == 0.0
    assert zero["status"] == stats.STATUS_DEFINED
    assert "zero discordance" in zero["reason"]
    full = stats.paired_power(expected_net_gain_percentage_points=20.0, discordance_rate=0.2, number_of_rows=200)
    assert full["power"] > 0.999


def test_r117_zero_effect_rejection_rate_stays_at_or_below_alpha() -> None:
    for number_of_rows in (20, 100, 400):
        power = stats.paired_power(
            expected_net_gain_percentage_points=0.0, discordance_rate=0.3, number_of_rows=number_of_rows, alpha=0.05
        )["power"]
        assert power <= 0.05 + 1e-12


def test_r117_simulation_agrees_with_exact_power_for_seeded_toy_case() -> None:
    exact = stats.paired_power(
        expected_net_gain_percentage_points=3.0, discordance_rate=0.3, number_of_rows=50, alpha=0.05
    )["power"]
    simulated = stats.simulate_paired_power(
        expected_net_gain_percentage_points=3.0, discordance_rate=0.3, number_of_rows=50, replicates=20000, seed=11
    )
    assert simulated["simulated_rejection_rate"] == pytest.approx(exact, abs=0.02)
    again = stats.simulate_paired_power(
        expected_net_gain_percentage_points=3.0, discordance_rate=0.3, number_of_rows=50, replicates=20000, seed=11
    )
    assert again["simulated_rejection_rate"] == simulated["simulated_rejection_rate"]


@pytest.mark.parametrize(
    ("wins", "losses", "alpha", "minimum", "expected"),
    [
        (1, 0, 0.5, 0, False),  # p = 1/2 is not strictly below alpha = 1/2
        (5, 0, 0.1, 5, True),  # net gain exactly at the absolute threshold, p = 1/32 < 0.1
        (4, 1, 0.1, 5, False),  # net gain 3 is below the threshold even though p < 0.1
        (5, 5, 0.1, 0, False),  # zero net gain never rejects
        (0, 0, 0.1, 0, False),  # no discordant rows: p = 1 by convention
    ],
)
def test_r117_decision_boundaries(wins, losses, alpha, minimum, expected) -> None:
    assert stats.paired_sign_test_rejects(wins, losses, alpha=alpha, minimum_net_gain_rows=minimum) is expected


def test_r117_exact_one_sided_p_agrees_with_the_r46_gate_function() -> None:
    for wins in range(25):
        for losses in range(25):
            assert stats.exact_sign_test_p_value(wins, losses, "one_sided") == pytest.approx(
                one_sided_exact_sign_test_p_value(wins, losses), abs=1e-15
            )


def test_r117_absolute_net_gain_threshold_stays_five_rows_as_n_changes() -> None:
    small = stats.paired_power(expected_net_gain_percentage_points=10, discordance_rate=0.3, number_of_rows=10)
    large = stats.paired_power(expected_net_gain_percentage_points=10, discordance_rate=0.3, number_of_rows=1000)
    assert small["required_net_gain_rows"] == 5.0
    assert large["required_net_gain_rows"] == 5.0
    fixed = stats.paired_power(
        expected_net_gain_percentage_points=10,
        discordance_rate=0.3,
        number_of_rows=1000,
        net_gain_rule="fixed_rate",
        minimum_net_gain_rate=0.01,
    )
    assert fixed["required_net_gain_rows"] == pytest.approx(10.0)


def test_r117_target_search_reports_first_grid_point_and_no_unique_promise() -> None:
    planned = stats.rows_for_target_power(
        expected_net_gain_percentage_points=5.0, discordance_rate=0.3, target_power=0.8, max_rows=1200, grid_step=20
    )
    first = planned["first_grid_rows_reaching_target"]
    assert first is not None
    assert stats.paired_power(
        expected_net_gain_percentage_points=5.0, discordance_rate=0.3, number_of_rows=first
    )["power"] >= 0.8
    earlier = [point for point in planned["power_curve"] if point["number_of_rows"] < first]
    assert all(point["power"] < 0.8 for point in earlier)
    assert any("not a unique" in text for text in planned["assumptions"])


def test_r117_unreachable_target_is_reported_not_invented() -> None:
    planned = stats.rows_for_target_power(
        expected_net_gain_percentage_points=0.0, discordance_rate=0.3, target_power=0.8, max_rows=200, grid_step=50
    )
    assert planned["status"] == stats.STATUS_NOT_REACHED
    assert planned["first_grid_rows_reaching_target"] is None
    assert planned["power_at_first_grid_rows"] is None


def test_r117_sensitivity_table_flags_impossible_scenarios_without_raising() -> None:
    table = stats.sensitivity_table(
        gains_percentage_points=[5.0, 40.0],
        discordance_rates=[0.2],
        target_power=0.8,
        max_rows=300,
        grid_step=30,
    )
    by_gain = {row["expected_net_gain_percentage_points"]: row for row in table}
    assert by_gain[40.0]["status"] == stats.STATUS_IMPOSSIBLE_SCENARIO
    assert by_gain[40.0]["first_grid_rows_reaching_target"] is None
    assert by_gain[5.0]["status"] in (stats.STATUS_DEFINED, stats.STATUS_NOT_REACHED)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"number_of_rows": 0}, "number_of_rows"),
        ({"discordance_rate": 1.5}, "discordance_rate"),
        ({"discordance_rate": 0.1, "expected_net_gain_percentage_points": 20.0}, "impossible"),
        ({"alpha": 0.7}, "alpha"),
        ({"alpha": 0.05, "sidedness": "three_sided"}, "sidedness"),
        ({"net_gain_rule": "magic"}, "net_gain_rule"),
    ],
)
def test_r117_rejects_invalid_scenarios(kwargs, message) -> None:
    base = {"expected_net_gain_percentage_points": 5.0, "discordance_rate": 0.3, "number_of_rows": 100}
    base.update(kwargs)
    with pytest.raises(ValueError, match=message):
        stats.paired_power(**base)


# ----------------------------------------------------------------------------------------------------------------------
# R120: paired effect-size view
# ----------------------------------------------------------------------------------------------------------------------


def _ten_row_fixture() -> list[stats.PairedRow]:
    rows = [_row(f"w{index}", None, False, True) for index in range(3)]  # wrong -> right: b = 3
    rows.append(_row("l0", None, True, False))  # right -> wrong: c = 1
    rows += [_row(f"t{index}", None, True, True) for index in range(3)]
    rows += [_row(f"f{index}", None, False, False) for index in range(3)]
    return rows


def test_r120_hand_computed_arithmetic_on_a_ten_row_fixture() -> None:
    view = stats.paired_effect_size_view(
        _ten_row_fixture(), dataset_id="synthetic-ten", resamples=30, minimum_units_per_bucket=1
    )
    assert view["denominator_scored_paired_rows"] == 10
    assert (view["wins_b_wrong_to_right"], view["losses_c_right_to_wrong"]) == (3, 1)
    assert view["discordant_rows"] == 4
    assert view["discordance_rate"] == pytest.approx(0.4)
    assert view["net_gain_rows"] == 2
    assert view["net_gain_percentage_points"] == pytest.approx(20.0)
    assert view["one_sided_exact_p_value"] == pytest.approx(5 / 16)  # P[Binomial(4, 1/2) >= 3]
    assert view["two_sided_exact_mcnemar_p_value"] == pytest.approx(10 / 16)  # min(1, 2 * P[Binomial(4,1/2) <= 1])
    assert view["row_uncertainty_interval_pp"] is not None
    assert view["noise_reference"]["status"] == stats.STATUS_NO_NOISE_REFERENCE


def test_r120_missing_noise_reference_is_null_not_zero() -> None:
    view = stats.paired_effect_size_view(_ten_row_fixture(), dataset_id="synthetic-ten", resamples=10)
    noise = view["noise_reference"]
    assert noise["within_seed_repeat_sd_pp"] is None
    assert noise["between_seed_sd_pp"] is None
    assert noise["gain_exceeds_each_noise_sd"] is None


def _noise_report(number_of_rows: int) -> dict:
    replicates = {
        f"seed{seed}": [[True] * (number_of_rows // 2) + [False] * (number_of_rows - number_of_rows // 2)] * 2
        for seed in range(3)
    }
    return summarize_noise_floor(replicates, bootstrap_resamples=20, bootstrap_seed=1)


def test_r120_noise_reference_with_mismatched_dataset_is_withheld() -> None:
    view = stats.paired_effect_size_view(
        _ten_row_fixture(),
        dataset_id="synthetic-ten",
        resamples=10,
        noise_reference={"dataset_id": "other-dataset", "noise_floor": _noise_report(10)},
    )
    assert view["noise_reference"]["status"] == stats.STATUS_INCOMPARABLE_NOISE_REFERENCE
    assert view["noise_reference"]["between_seed_sd_pp"] is None


def test_r120_noise_reference_with_different_row_count_is_withheld() -> None:
    view = stats.paired_effect_size_view(
        _ten_row_fixture(),
        dataset_id="synthetic-ten",
        resamples=10,
        noise_reference={"dataset_id": "synthetic-ten", "noise_floor": _noise_report(20)},
    )
    assert view["noise_reference"]["status"] == stats.STATUS_INCOMPARABLE_NOISE_REFERENCE
    assert view["noise_reference"]["within_seed_repeat_sd_pp"] is None


def test_r120_comparable_noise_reference_converts_units_and_keeps_sources_separate() -> None:
    # Manual noise numbers in accuracy units; the view converts them to percentage points.
    noise = {"number_of_rows": 10, "within_seed_repeat_sd": 0.01, "between_seed_sd": 0.02}
    big_gain = [_row(f"w{index}", None, False, True) for index in range(6)] + [
        _row(f"t{index}", None, True, True) for index in range(4)
    ]
    view = stats.paired_effect_size_view(
        big_gain, dataset_id="synthetic", resamples=10, noise_reference={"dataset_id": "synthetic", "noise_floor": noise}
    )
    assert view["noise_reference"]["status"] == stats.STATUS_DEFINED
    assert view["noise_reference"]["within_seed_repeat_sd_pp"] == pytest.approx(1.0)
    assert view["noise_reference"]["between_seed_sd_pp"] == pytest.approx(2.0)
    assert view["net_gain_percentage_points"] == pytest.approx(60.0)
    assert view["noise_reference"]["gain_exceeds_each_noise_sd"] is True
    # A 10 pp gain against a 20 pp training-seed SD does not exceed that noise, so the flag must be False.
    small = [_row("w0", None, False, True)] + [_row(f"t{index}", None, True, True) for index in range(9)]
    noisier = {"number_of_rows": 10, "within_seed_repeat_sd": 0.01, "between_seed_sd": 0.2}
    weak = stats.paired_effect_size_view(
        small, dataset_id="synthetic", resamples=10, noise_reference={"dataset_id": "synthetic", "noise_floor": noisier}
    )
    assert weak["net_gain_percentage_points"] == pytest.approx(10.0)
    assert weak["noise_reference"]["between_seed_sd_pp"] == pytest.approx(20.0)
    assert weak["noise_reference"]["gain_exceeds_each_noise_sd"] is False


def test_r120_all_unscored_has_undefined_denominator_and_no_gain() -> None:
    rows = [_row("a", "x", None, True), _row("b", "x", True, None)]
    view = stats.paired_effect_size_view(rows, dataset_id="synthetic", resamples=10)
    assert view["status"] == stats.STATUS_UNDEFINED_DENOMINATOR
    assert view["denominator_scored_paired_rows"] == 0
    assert view["net_gain_percentage_points"] is None
    assert view["discordance_rate"] is None
    assert view["rows_unscored"] == 2


def test_r120_zero_discordance_reports_zero_gain_and_p_of_one() -> None:
    rows = [_row(f"t{index}", None, True, True) for index in range(5)]
    view = stats.paired_effect_size_view(rows, dataset_id="synthetic", resamples=10, minimum_units_per_bucket=1)
    assert view["discordant_rows"] == 0
    assert view["net_gain_percentage_points"] == 0.0
    assert view["one_sided_exact_p_value"] == 1.0


def test_r120_rejects_numeric_rows_and_empty_dataset_id() -> None:
    with pytest.raises(ValueError, match="boolean"):
        stats.paired_effect_size_view([_row("a", None, 1.0, 2.0)], dataset_id="synthetic", resamples=10)
    with pytest.raises(ValueError, match="dataset_id"):
        stats.paired_effect_size_view(_ten_row_fixture(), dataset_id="", resamples=10)


def test_r120_noise_floor_must_be_a_mapping() -> None:
    with pytest.raises(TypeError, match="noise_floor"):
        stats.paired_effect_size_view(
            _ten_row_fixture(), dataset_id="synthetic-ten", resamples=10, noise_reference={"dataset_id": "synthetic-ten", "noise_floor": 3}
        )


# ----------------------------------------------------------------------------------------------------------------------
# CLI and document parsing
# ----------------------------------------------------------------------------------------------------------------------


def test_cli_power_prints_json_and_rejects_bad_input(tmp_path, capsys) -> None:
    assert stats.main(["power", "--gain-pp", "0", "--discordance", "0.3", "--rows", "50"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["power"] <= 0.05 + 1e-12
    assert stats.main(["power", "--gain-pp", "50", "--discordance", "0.3", "--rows", "50"]) == 2
    assert "impossible" in capsys.readouterr().err


def test_cli_bootstrap_reads_row_document(tmp_path, capsys) -> None:
    document = {"rows": [{"row_id": "a", "bucket": "x", "incumbent": False, "candidate": True}]}
    path = tmp_path / "rows.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    assert stats.main(["bootstrap", "--rows", str(path), "--resamples", "20", "--min-units", "1"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["buckets"]["x"]["paired_change_pp"] == 100.0


def test_paired_rows_document_requires_row_list() -> None:
    with pytest.raises(TypeError, match="rows"):
        stats.paired_rows_from_document({"not_rows": []})

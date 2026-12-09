"""Paired statistics for evaluation comparisons: R116 bootstrap intervals, R117 power, R120 effect-size view. [host]

Every output carries its assumptions and a metric status (defined, undefined-denominator, insufficient-coverage,
nonfinite, unsupported, no-noise-reference, incomparable-noise-reference). Nothing here reads protected or
selection evaluation files; callers pass rows explicitly.

Conventions
- A paired row is scored only when both incumbent and candidate values are present. A missing value (None) is
  unscored, never zero. A row with bucket None is counted in the overall statistic but never as a bucket named "None".
- Resampling units: "row" resamples scored rows; "cluster" resamples source/template families, so rows from one family
  are drawn together. Row-level intervals ignore within-family dependence and are narrower than cluster intervals when
  rows in a family agree with each other.
- Bootstrap: percentile intervals from seeded draws with replacement. The same draws are used for every bucket, so
  bucket intervals stay paired with each other. Replicates where a bucket has no scored units are counted, not treated
  as zero.
- Sign test (R46 convention): b = wrong->right, c = right->wrong. One-sided p = P[Binomial(b+c, 1/2) >= b], computed
  exactly. Two-sided exact McNemar p = min(1, 2 P[Binomial(b+c, 1/2) <= min(b, c)]). A rejection requires the net gain
  b-c to meet the declared threshold and p < alpha with exact arithmetic (no floating-point boundary ambiguity).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from tools.ffn_observatory.research.gates import one_sided_exact_sign_test_p_value

LABEL_HOST = "[host]"

STATUS_DEFINED = "defined"
STATUS_UNDEFINED_DENOMINATOR = "undefined-denominator"
STATUS_INSUFFICIENT_COVERAGE = "insufficient-coverage"
STATUS_NONFINITE = "nonfinite"
STATUS_UNSUPPORTED = "unsupported"
STATUS_NOT_REACHED = "not-reached-within-max-rows"
STATUS_NO_NOISE_REFERENCE = "no-noise-reference"
STATUS_INCOMPARABLE_NOISE_REFERENCE = "incomparable-noise-reference"
STATUS_IMPOSSIBLE_SCENARIO = "impossible-scenario"

RESAMPLING_UNITS = ("row", "cluster")
NONFINITE_POLICIES = ("fail", "flag")
SIDEDNESS_OPTIONS = ("one_sided", "two_sided")
NET_GAIN_RULES = ("absolute_rows", "fixed_rate")
OVERALL_KEY = "overall"


@dataclass(frozen=True)
class PairedRow:
    """One row evaluated by both the incumbent and the candidate. Values are bool (correctness) or finite-or-not float."""

    row_id: str
    bucket: str | None
    cluster_id: str | None
    incumbent: bool | float | None
    candidate: bool | float | None


@dataclass(frozen=True)
class _ResolvedRow:
    row: PairedRow
    state: str  # "scored" | "unscored" | "nonfinite"
    incumbent_value: float
    candidate_value: float


# ----------------------------------------------------------------------------------------------------------------------
# Input validation
# ----------------------------------------------------------------------------------------------------------------------


def _value_kind(value: object) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "boolean"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return "numeric"
    raise TypeError(f"paired values must be bool, int, float or None, got {value!r}")


def _classify_rows(rows: Sequence[PairedRow], resampling_unit: str, nonfinite_policy: str) -> tuple[str, list[_ResolvedRow]]:
    if resampling_unit not in RESAMPLING_UNITS:
        raise ValueError(f"resampling_unit must be one of {RESAMPLING_UNITS}, got {resampling_unit!r}")
    if nonfinite_policy not in NONFINITE_POLICIES:
        raise ValueError(f"nonfinite_policy must be one of {NONFINITE_POLICIES}, got {nonfinite_policy!r}")
    if len(rows) == 0:
        raise ValueError("no rows to summarize")
    seen_row_ids: set[str] = set()
    kinds: set[str] = set()
    for row in rows:
        if not isinstance(row.row_id, str) or not row.row_id:
            raise ValueError(f"row_id must be a non-empty string, got {row.row_id!r}")
        if row.row_id in seen_row_ids:
            raise ValueError(f"duplicate row_id {row.row_id!r}: paired identities must be unique")
        seen_row_ids.add(row.row_id)
        if row.bucket is not None and not isinstance(row.bucket, str):
            raise TypeError(f"bucket must be a string or None, got {row.bucket!r}")
        if resampling_unit == "cluster" and (not isinstance(row.cluster_id, str) or not row.cluster_id):
            raise ValueError(f"cluster resampling needs a cluster_id for every row; row {row.row_id!r} has none")
        for value in (row.incumbent, row.candidate):
            if value is not None:
                kinds.add(_value_kind(value))
    if len(kinds) > 1:
        raise ValueError("incumbent and candidate values mix boolean correctness with numeric values")
    value_kind = kinds.pop() if kinds else "boolean"

    resolved: list[_ResolvedRow] = []
    for row in rows:
        if row.incumbent is None or row.candidate is None:
            resolved.append(_ResolvedRow(row, "unscored", math.nan, math.nan))
            continue
        incumbent_value = float(row.incumbent)
        candidate_value = float(row.candidate)
        if not (math.isfinite(incumbent_value) and math.isfinite(candidate_value)):
            if nonfinite_policy == "fail":
                raise ValueError(f"row {row.row_id!r} has a nonfinite value; failing collection (nonfinite_policy=fail)")
            resolved.append(_ResolvedRow(row, "nonfinite", math.nan, math.nan))
            continue
        resolved.append(_ResolvedRow(row, "scored", incumbent_value, candidate_value))
    return value_kind, resolved


# ----------------------------------------------------------------------------------------------------------------------
# R116: paired bootstrap intervals
# ----------------------------------------------------------------------------------------------------------------------


def _percentile_interval(values: np.ndarray, confidence_percent: float) -> list[float] | None:
    if values.size < 2:
        return None
    tail_percent = (100.0 - confidence_percent) / 2.0
    low, high = np.percentile(values, [tail_percent, 100.0 - tail_percent])
    return [float(low), float(high)]


def _bootstrap_totals(unit_matrix: np.ndarray, resamples: int, rng: np.random.Generator) -> np.ndarray:
    """unit_matrix: (units, columns, 3) of [scored_count, candidate_sum, difference_sum].

    Returns (resamples, columns, 3). Each replicate draws `units` units with replacement."""
    number_of_units = unit_matrix.shape[0]
    totals = np.empty((resamples, unit_matrix.shape[1], 3))
    for replicate_index in range(resamples):
        drawn_unit_indices = rng.integers(0, number_of_units, size=number_of_units)
        totals[replicate_index] = unit_matrix[drawn_unit_indices].sum(axis=0)
    return totals


def _column_status(
    scored_count: int, nonfinite_count: int, units_in_column: int, minimum_units_per_bucket: int
) -> tuple[str, str]:
    if nonfinite_count > 0:
        return STATUS_NONFINITE, f"{nonfinite_count} nonfinite row(s) flagged; estimates withheld"
    if scored_count == 0:
        return STATUS_UNDEFINED_DENOMINATOR, "no scored paired rows (all unscored or unassigned); no estimate"
    if units_in_column < minimum_units_per_bucket:
        return (
            STATUS_INSUFFICIENT_COVERAGE,
            f"{units_in_column} resampling unit(s) below declared minimum {minimum_units_per_bucket}; no interval",
        )
    return STATUS_DEFINED, "defined"


def _summarize_column(
    *,
    matrix_column: np.ndarray,
    replicate_column: np.ndarray | None,
    counts: Mapping[str, int],
    value_kind: str,
    confidence_percent: float,
    minimum_units_per_bucket: int,
) -> dict[str, Any]:
    scored_count, candidate_sum, difference_sum = (float(value) for value in matrix_column.sum(axis=0))
    scored_count_int = round(scored_count)
    units_in_column = int(np.count_nonzero(matrix_column[:, 0]))
    status, reason = _column_status(
        scored_count_int, counts["nonfinite"], units_in_column, minimum_units_per_bucket
    )
    has_estimate = status in (STATUS_DEFINED, STATUS_INSUFFICIENT_COVERAGE)
    summary: dict[str, Any] = {
        "rows_total": counts["total"],
        "rows_scored": scored_count_int,
        "rows_unscored": counts["unscored"],
        "rows_nonfinite": counts["nonfinite"],
        "resampling_units": units_in_column,
        "status": status,
        "reason": reason,
    }
    if value_kind == "boolean":
        summary["wins_b"] = counts["wins"]
        summary["losses_c"] = counts["losses"]
        summary["candidate_accuracy"] = candidate_sum / scored_count if has_estimate else None
        summary["incumbent_accuracy"] = (candidate_sum - difference_sum) / scored_count if has_estimate else None
    summary["paired_mean_difference"] = difference_sum / scored_count if has_estimate else None
    if value_kind == "boolean":
        summary["paired_change_pp"] = 100.0 * summary["paired_mean_difference"] if has_estimate else None

    intervals: dict[str, list[float] | None] = {
        "paired_mean_difference_interval": None,
        "candidate_accuracy_interval": None,
        "paired_change_pp_interval": None,
    }
    undefined_replicate_count = 0
    if replicate_column is not None:
        valid = replicate_column[:, 0] > 0
        undefined_replicate_count = int(np.count_nonzero(~valid))
        if status == STATUS_DEFINED:
            differences = replicate_column[valid, 2] / replicate_column[valid, 0]
            intervals["paired_mean_difference_interval"] = _percentile_interval(differences, confidence_percent)
            if value_kind == "boolean":
                accuracies = replicate_column[valid, 1] / replicate_column[valid, 0]
                intervals["candidate_accuracy_interval"] = _percentile_interval(accuracies, confidence_percent)
                pp_interval = _percentile_interval(100.0 * differences, confidence_percent)
                intervals["paired_change_pp_interval"] = pp_interval
    if value_kind != "boolean":
        intervals.pop("candidate_accuracy_interval")
        intervals.pop("paired_change_pp_interval")
    summary.update(intervals)
    summary["undefined_replicate_count"] = undefined_replicate_count
    return summary


def paired_bucket_bootstrap_intervals(
    rows: Sequence[PairedRow],
    *,
    resampling_unit: str = "row",
    resamples: int = 1000,
    seed: int = 0,
    confidence_percent: float = 95.0,
    minimum_units_per_bucket: int = 10,
    nonfinite_policy: str = "fail",
) -> dict[str, Any]:
    """R116: seeded paired percentile intervals for the overall set and for each named bucket.

    Declared metrics (boolean correctness): candidate_accuracy, incumbent_accuracy, paired_mean_difference (the
    accuracy change as a proportion), paired_change_pp (the same in percentage points). Numeric values: only
    paired_mean_difference. Interval bounds are reported for each defined column; insufficient or undefined columns
    carry no interval.
    """
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")
    if not 0.0 < confidence_percent < 100.0:
        raise ValueError(f"confidence_percent must be in (0, 100), got {confidence_percent}")
    if minimum_units_per_bucket < 1:
        raise ValueError(f"minimum_units_per_bucket must be at least 1, got {minimum_units_per_bucket}")

    value_kind, resolved = _classify_rows(rows, resampling_unit, nonfinite_policy)
    bucket_names = sorted({item.row.bucket for item in resolved if item.row.bucket is not None})
    column_of_bucket = {name: position + 1 for position, name in enumerate(bucket_names)}
    number_of_columns = len(bucket_names) + 1  # column 0 is the overall set

    unit_index: dict[str, int] = {}
    for item in resolved:
        if item.state == "scored":
            unit_key = item.row.row_id if resampling_unit == "row" else item.row.cluster_id
            unit_index.setdefault(unit_key, len(unit_index))
    unit_matrix = np.zeros((len(unit_index), number_of_columns, 3))
    column_counts = [
        {"total": 0, "scored": 0, "unscored": 0, "nonfinite": 0, "wins": 0, "losses": 0}
        for _ in range(number_of_columns)
    ]
    for item in resolved:
        columns = [0] if item.row.bucket is None else [0, column_of_bucket[item.row.bucket]]
        for column in columns:
            counts = column_counts[column]
            counts["total"] += 1
            if item.state == "unscored":
                counts["unscored"] += 1
            elif item.state == "nonfinite":
                counts["nonfinite"] += 1
        if item.state != "scored":
            continue
        unit_key = item.row.row_id if resampling_unit == "row" else item.row.cluster_id
        difference = item.candidate_value - item.incumbent_value
        for column in columns:
            unit_matrix[unit_index[unit_key], column] += (1.0, item.candidate_value, difference)
            if value_kind == "boolean":
                column_counts[column]["wins"] += int(item.candidate_value == 1.0 and item.incumbent_value == 0.0)
                column_counts[column]["losses"] += int(item.candidate_value == 0.0 and item.incumbent_value == 1.0)
    for counts in column_counts:
        counts["scored"] = counts["total"] - counts["unscored"] - counts["nonfinite"]

    replicate_totals = None
    if unit_matrix.shape[0] > 0:
        rng = np.random.default_rng(seed)
        replicate_totals = _bootstrap_totals(unit_matrix, resamples, rng)

    def column_summary(column_index: int) -> dict[str, Any]:
        return _summarize_column(
            matrix_column=unit_matrix[:, column_index, :],
            replicate_column=None if replicate_totals is None else replicate_totals[:, column_index, :],
            counts=column_counts[column_index],
            value_kind=value_kind,
            confidence_percent=confidence_percent,
            minimum_units_per_bucket=minimum_units_per_bucket,
        )

    overall = column_summary(0)
    buckets = {name: column_summary(column_of_bucket[name]) for name in bucket_names}
    unassigned_rows = sum(1 for item in resolved if item.row.bucket is None)
    return {
        "label": LABEL_HOST,
        "method": "paired-percentile-bootstrap",
        "value_kind": value_kind,
        "resampling_unit": resampling_unit,
        "resampling_units_with_scored_rows": int(unit_matrix.shape[0]),
        "resamples": resamples,
        "seed": seed,
        "confidence_percent": confidence_percent,
        "minimum_units_per_bucket": minimum_units_per_bucket,
        "nonfinite_policy": nonfinite_policy,
        "rows_total": len(resolved),
        "rows_unassigned_bucket": unassigned_rows,
        "assumptions": [
            "Scored rows are paired by row_id: both incumbent and candidate values are present and finite.",
            "Unscored rows (None) leave the denominator; they are never counted as zero.",
            "Rows without a bucket are in the overall set only and are never reported as a bucket named None.",
            f"Resampling unit is {resampling_unit}; units with no scored rows are not drawn.",
            "Percentile interval over seeded replicates; replicates with an empty bucket are counted, not zeroed.",
            "The same replicate draws are used for every bucket, so bucket intervals share one resampling design.",
        ],
        OVERALL_KEY: overall,
        "buckets": buckets,
    }


# ----------------------------------------------------------------------------------------------------------------------
# R117: exact sign-test rule, power and sample-size scenarios
# ----------------------------------------------------------------------------------------------------------------------


@functools.cache
def _log_factorial_table(size: int) -> np.ndarray:
    return np.array([math.lgamma(index + 1) for index in range(size + 1)])


def _log_binomial_probability(number_of_trials: int, successes: np.ndarray, success_probability: float) -> np.ndarray:
    table = _log_factorial_table(number_of_trials)
    if success_probability == 0.0:
        return np.where(successes == 0, 0.0, -np.inf)
    if success_probability == 1.0:
        return np.where(successes == number_of_trials, 0.0, -np.inf)
    failures = number_of_trials - successes
    return (
        table[number_of_trials]
        - table[successes]
        - table[failures]
        + successes * math.log(success_probability)
        + failures * math.log1p(-success_probability)
    )


@functools.cache
def _alpha_rejection_lower_bound(number_of_discordant_pairs: int, alpha: Fraction, sidedness: str) -> int:
    """Smallest wins count b at which the exact sign test rejects, ignoring the net-gain threshold.

    Returns number_of_discordant_pairs + 1 when no wins count rejects. Exact integer arithmetic throughout."""
    trials = number_of_discordant_pairs
    numerator, denominator = alpha.numerator, alpha.denominator
    if sidedness == "one_sided":
        # p(b) = P[Binomial(m, 1/2) >= b] is nonincreasing in b; find the smallest b with p(b) < alpha.
        coefficient = 1  # C(m, m)
        tail_count = 0
        best = trials + 1
        for wins in range(trials, -1, -1):
            tail_count += coefficient
            if tail_count * denominator < numerator * 2**trials:
                best = wins
            if wins > 0:
                coefficient = coefficient * wins // (trials - wins + 1)  # C(m, wins-1)
        return best
    # Two-sided exact McNemar: p = min(1, 2 P[Binomial(m, 1/2) <= c]) with c = min(b, c) < m/2 for a gain.
    coefficient = 1  # C(m, 0)
    prefix_count = 0
    best_losses: int | None = None
    for losses in range(trials + 1):
        if 2 * losses >= trials:
            break
        prefix_count += coefficient
        if 2 * prefix_count * denominator < numerator * 2**trials:
            best_losses = losses
        coefficient = coefficient * (trials - losses) // (losses + 1)  # C(m, losses+1)
    if best_losses is None:
        return trials + 1
    return trials - best_losses


def _validate_alpha(alpha: float) -> Fraction:
    if not 0.0 < alpha <= 0.5:
        raise ValueError(f"alpha must be in (0, 0.5] for a sign-test decision, got {alpha}")
    return Fraction(alpha)


def _validate_sidedness(sidedness: str) -> None:
    if sidedness not in SIDEDNESS_OPTIONS:
        raise ValueError(f"sidedness must be one of {SIDEDNESS_OPTIONS}, got {sidedness!r}")


def exact_sign_test_p_value(wins: int, losses: int, sidedness: str = "one_sided") -> float:
    """Exact p-value. One-sided matches gates.one_sided_exact_sign_test_p_value; two-sided is exact McNemar."""
    _validate_sidedness(sidedness)
    if wins < 0 or losses < 0:
        raise ValueError("discordant counts cannot be negative")
    trials = wins + losses
    if trials == 0:
        return 1.0
    if sidedness == "one_sided":
        return one_sided_exact_sign_test_p_value(wins, losses)
    smaller = min(wins, losses)
    tail = sum(math.comb(trials, index) for index in range(smaller + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2**trials)))


def paired_sign_test_rejects(
    wins: int,
    losses: int,
    *,
    alpha: float = 0.05,
    sidedness: str = "one_sided",
    minimum_net_gain_rows: float = 5,
) -> bool:
    """Decision rule: net gain wins-losses >= minimum_net_gain_rows AND exact p < alpha (strict)."""
    alpha_fraction = _validate_alpha(alpha)
    _validate_sidedness(sidedness)
    if wins < 0 or losses < 0:
        raise ValueError("discordant counts cannot be negative")
    if wins - losses < minimum_net_gain_rows:
        return False
    threshold = _rejection_threshold(wins + losses, alpha_fraction, sidedness, Fraction(minimum_net_gain_rows))
    return wins >= threshold


def _rejection_threshold(number_of_discordant_pairs: int, alpha: Fraction, sidedness: str, net_gain: Fraction) -> int:
    """Smallest wins count that satisfies both the exact test and wins - losses >= net_gain."""
    alpha_bound = _alpha_rejection_lower_bound(number_of_discordant_pairs, alpha, sidedness)
    gain_bound = math.ceil((number_of_discordant_pairs + net_gain) / 2)
    return max(alpha_bound, gain_bound, 0)


def paired_power(
    *,
    expected_net_gain_percentage_points: float,
    discordance_rate: float,
    number_of_rows: int,
    alpha: float = 0.05,
    sidedness: str = "one_sided",
    net_gain_rule: str = "absolute_rows",
    minimum_net_gain_rows: float = 5,
    minimum_net_gain_rate: float = 0.0,
) -> dict[str, Any]:
    """R117: exact power of the paired sign-test gate for one row count, under an explicit gain and discordance.

    Model: each row is independently wrong->right with probability p_b, right->wrong with p_c, and agrees otherwise,
    with p_b + p_c = discordance_rate and p_b - p_c = expected gain. Given m discordant rows, wins ~ Binomial(m, pi)
    with pi = p_b / (p_b + p_c). The rule rejects at the exact threshold above. Power is the exact sum over m.

    net_gain_rule "absolute_rows" keeps the threshold at minimum_net_gain_rows regardless of N (the current R46 gate).
    "fixed_rate" uses minimum_net_gain_rate * N rows instead.
    """
    if number_of_rows < 1:
        raise ValueError(f"number_of_rows must be at least 1, got {number_of_rows}")
    if not 0.0 <= discordance_rate <= 1.0:
        raise ValueError(f"discordance_rate must be in [0, 1], got {discordance_rate}")
    if net_gain_rule not in NET_GAIN_RULES:
        raise ValueError(f"net_gain_rule must be one of {NET_GAIN_RULES}, got {net_gain_rule!r}")
    if not 0.0 <= minimum_net_gain_rate <= 1.0:
        raise ValueError(f"minimum_net_gain_rate must be in [0, 1], got {minimum_net_gain_rate}")
    if minimum_net_gain_rows < 0:
        raise ValueError(f"minimum_net_gain_rows cannot be negative, got {minimum_net_gain_rows}")
    alpha_fraction = _validate_alpha(alpha)
    _validate_sidedness(sidedness)
    gain = expected_net_gain_percentage_points / 100.0
    if abs(gain) > discordance_rate + 1e-12:
        raise ValueError(
            f"expected net gain {gain:.6g} exceeds discordance {discordance_rate:.6g}: impossible scenario"
        )
    if net_gain_rule == "absolute_rows":
        threshold_rows = Fraction(minimum_net_gain_rows)
    else:
        threshold_rows = Fraction(minimum_net_gain_rate) * number_of_rows
    assumptions = [
        "Rows are independent; each row is wrong->right, right->wrong, or agrees (no other dependence).",
        "Discordance rate and expected gain are declared inputs, not estimates from data.",
        f"Decision rule: wins - losses >= threshold and exact {sidedness} sign-test p < alpha (strict).",
    ]
    if net_gain_rule == "absolute_rows":
        assumptions.append(
            f"Net-gain gate is an absolute {minimum_net_gain_rows:g} rows at every N (not a fixed rate)."
        )
    else:
        assumptions.append(f"Net-gain gate is a fixed rate {minimum_net_gain_rate:g} of N rows.")

    if discordance_rate == 0.0:
        return {
            "label": LABEL_HOST,
            "status": STATUS_DEFINED,
            "reason": "zero discordance: no discordant pairs, so the sign test cannot reject",
            "power": 0.0,
            "number_of_rows": number_of_rows,
            "required_net_gain_rows": float(threshold_rows),
            "alpha": alpha,
            "sidedness": sidedness,
            "net_gain_rule": net_gain_rule,
            "assumptions": assumptions,
        }

    pi = min(1.0, max(0.0, 0.5 + gain / (2.0 * discordance_rate)))
    mean_discordant = number_of_rows * discordance_rate
    spread = math.sqrt(number_of_rows * discordance_rate * (1.0 - discordance_rate))
    lowest_m = max(0, math.floor(mean_discordant - 9.0 * spread - 1.0))
    highest_m = min(number_of_rows, math.ceil(mean_discordant + 9.0 * spread + 1.0))
    discordant_counts = np.arange(lowest_m, highest_m + 1)
    discordant_log_probability = _log_binomial_probability(number_of_rows, discordant_counts, discordance_rate)

    power = 0.0
    for position, discordant_count in enumerate(discordant_counts):
        lower_bound = _rejection_threshold(int(discordant_count), alpha_fraction, sidedness, threshold_rows)
        if lower_bound > discordant_count:
            continue
        wins_values = np.arange(lower_bound, int(discordant_count) + 1)
        wins_probability = np.exp(_log_binomial_probability(int(discordant_count), wins_values, pi))
        power += math.exp(discordant_log_probability[position]) * float(wins_probability.sum())
    return {
        "label": LABEL_HOST,
        "status": STATUS_DEFINED,
        "reason": "defined",
        "power": float(min(1.0, power)),
        "number_of_rows": number_of_rows,
        "expected_discordant_rows": mean_discordant,
        "expected_net_gain_rows": number_of_rows * gain,
        "required_net_gain_rows": float(threshold_rows),
        "wrong_to_right_probability": (discordance_rate + gain) / 2.0,
        "right_to_wrong_probability": (discordance_rate - gain) / 2.0,
        "win_share_given_discordant": pi,
        "alpha": alpha,
        "sidedness": sidedness,
        "net_gain_rule": net_gain_rule,
        "assumptions": assumptions,
    }


def rows_for_target_power(
    *,
    expected_net_gain_percentage_points: float,
    discordance_rate: float,
    target_power: float,
    alpha: float = 0.05,
    sidedness: str = "one_sided",
    net_gain_rule: str = "absolute_rows",
    minimum_net_gain_rows: float = 5,
    minimum_net_gain_rate: float = 0.0,
    max_rows: int = 2000,
    grid_step: int = 10,
) -> dict[str, Any]:
    """First grid row count (grid_step, 2*grid_step, ...) whose exact power reaches target_power.

    The power curve is not guaranteed monotone in N, so the first grid point is one row count that meets the target
    under the declared assumptions, not a unique sample-size promise."""
    if not 0.0 < target_power < 1.0:
        raise ValueError(f"target_power must be in (0, 1), got {target_power}")
    if max_rows < 1 or grid_step < 1:
        raise ValueError("max_rows and grid_step must be at least 1")
    curve: list[tuple[int, float]] = []
    first_rows: int | None = None
    for number_of_rows in range(grid_step, max_rows + 1, grid_step):
        result = paired_power(
            expected_net_gain_percentage_points=expected_net_gain_percentage_points,
            discordance_rate=discordance_rate,
            number_of_rows=number_of_rows,
            alpha=alpha,
            sidedness=sidedness,
            net_gain_rule=net_gain_rule,
            minimum_net_gain_rows=minimum_net_gain_rows,
            minimum_net_gain_rate=minimum_net_gain_rate,
        )
        curve.append((number_of_rows, result["power"]))
        if first_rows is None and result["power"] >= target_power:
            first_rows = number_of_rows
    return {
        "label": LABEL_HOST,
        "status": STATUS_DEFINED if first_rows is not None else STATUS_NOT_REACHED,
        "reason": "defined" if first_rows is not None else f"no grid point up to {max_rows} rows reaches the target",
        "first_grid_rows_reaching_target": first_rows,
        "power_at_first_grid_rows": None if first_rows is None else dict(curve)[first_rows],
        "target_power": target_power,
        "grid_step": grid_step,
        "max_rows": max_rows,
        "power_curve": [{"number_of_rows": rows, "power": power} for rows, power in curve],
        "assumptions": [
            "Grid search over row counts; power is not guaranteed monotone in N.",
            "The first grid point is one row count meeting the target under these assumptions, not a unique sample-size promise.",
            "Discordance alone does not fix a sample size: the answer depends on the declared gain and discordance.",
            "Scenario values are planning inputs, not measured effects.",
        ],
    }


def simulate_paired_power(
    *,
    expected_net_gain_percentage_points: float,
    discordance_rate: float,
    number_of_rows: int,
    alpha: float = 0.05,
    sidedness: str = "one_sided",
    minimum_net_gain_rows: float = 5,
    replicates: int = 20000,
    seed: int = 0,
) -> dict[str, Any]:
    """Seeded Monte Carlo rejection rate under the same row model as paired_power (absolute-row rule)."""
    if replicates < 1:
        raise ValueError(f"replicates must be at least 1, got {replicates}")
    gain = expected_net_gain_percentage_points / 100.0
    if abs(gain) > discordance_rate + 1e-12:
        raise ValueError("expected gain exceeds discordance: impossible scenario")
    wrong_to_right = (discordance_rate + gain) / 2.0
    right_to_wrong = (discordance_rate - gain) / 2.0
    rng = np.random.default_rng(seed)
    uniform = rng.random((replicates, number_of_rows))
    wins = (uniform < wrong_to_right).sum(axis=1)
    losses = ((uniform >= wrong_to_right) & (uniform < wrong_to_right + right_to_wrong)).sum(axis=1)
    alpha_fraction = _validate_alpha(alpha)
    rejections = 0
    for wins_count, losses_count in zip(wins.tolist(), losses.tolist(), strict=True):
        if wins_count - losses_count < minimum_net_gain_rows:
            continue
        threshold = _rejection_threshold(
            wins_count + losses_count, alpha_fraction, sidedness, Fraction(minimum_net_gain_rows)
        )
        rejections += int(wins_count >= threshold)
    rate = rejections / replicates
    return {
        "label": LABEL_HOST,
        "status": STATUS_DEFINED,
        "simulated_rejection_rate": rate,
        "monte_carlo_standard_error": math.sqrt(max(rate * (1.0 - rate), 0.0) / replicates),
        "replicates": replicates,
        "seed": seed,
    }


def sensitivity_table(
    *,
    gains_percentage_points: Sequence[float],
    discordance_rates: Sequence[float],
    alphas: Sequence[float] = (0.05,),
    target_power: float = 0.8,
    sidedness: str = "one_sided",
    net_gain_rule: str = "absolute_rows",
    minimum_net_gain_rows: float = 5,
    minimum_net_gain_rate: float = 0.0,
    max_rows: int = 2000,
    grid_step: int = 10,
) -> list[dict[str, Any]]:
    """Scenario grid for planning. Impossible scenarios (|gain| > discordance) are reported, not raised."""
    scenarios: list[dict[str, Any]] = []
    for gain_pp in gains_percentage_points:
        for discordance in discordance_rates:
            for alpha in alphas:
                scenario: dict[str, Any] = {
                    "expected_net_gain_percentage_points": gain_pp,
                    "discordance_rate": discordance,
                    "alpha": alpha,
                    "target_power": target_power,
                    "sidedness": sidedness,
                    "net_gain_rule": net_gain_rule,
                }
                if abs(gain_pp / 100.0) > discordance + 1e-12:
                    scenario.update(status=STATUS_IMPOSSIBLE_SCENARIO, first_grid_rows_reaching_target=None)
                    scenarios.append(scenario)
                    continue
                planned = rows_for_target_power(
                    expected_net_gain_percentage_points=gain_pp,
                    discordance_rate=discordance,
                    target_power=target_power,
                    alpha=alpha,
                    sidedness=sidedness,
                    net_gain_rule=net_gain_rule,
                    minimum_net_gain_rows=minimum_net_gain_rows,
                    minimum_net_gain_rate=minimum_net_gain_rate,
                    max_rows=max_rows,
                    grid_step=grid_step,
                )
                scenario.update(
                    status=planned["status"],
                    first_grid_rows_reaching_target=planned["first_grid_rows_reaching_target"],
                    power_at_first_grid_rows=planned["power_at_first_grid_rows"],
                    power_at_max_rows=planned["power_curve"][-1]["power"],
                )
                scenarios.append(scenario)
    return scenarios


# ----------------------------------------------------------------------------------------------------------------------
# R120: paired effect-size view
# ----------------------------------------------------------------------------------------------------------------------


def paired_effect_size_view(
    rows: Sequence[PairedRow],
    *,
    dataset_id: str,
    resampling_unit: str = "row",
    resamples: int = 1000,
    seed: int = 0,
    confidence_percent: float = 95.0,
    minimum_units_per_bucket: int = 10,
    noise_reference: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """R120: paired net gain in rows and percentage points, its interval, discordant counts and denominators.

    noise_reference, when given, is {"dataset_id": str, "noise_floor": <summarize_noise_floor output>}. It is combined
    with the row-paired gain only when dataset_id and the scored row count match; otherwise its numbers are withheld.
    Row-level uncertainty and training-seed variability are reported as separate quantities, never as one error bar.
    """
    if not dataset_id:
        raise ValueError("dataset_id must be a non-empty string")
    report = paired_bucket_bootstrap_intervals(
        rows,
        resampling_unit=resampling_unit,
        resamples=resamples,
        seed=seed,
        confidence_percent=confidence_percent,
        minimum_units_per_bucket=minimum_units_per_bucket,
    )
    if report["value_kind"] != "boolean":
        raise ValueError("R120 effect-size view needs boolean correctness rows (percentage points of accuracy)")
    overall = report[OVERALL_KEY]
    scored = overall["rows_scored"]
    wins = overall.get("wins_b", 0)
    losses = overall.get("losses_c", 0)
    discordant = wins + losses
    net_gain_rows = wins - losses
    undefined = scored == 0
    view: dict[str, Any] = {
        "label": LABEL_HOST,
        "dataset_id": dataset_id,
        "status": overall["status"],
        "reason": overall["reason"],
        "denominator_scored_paired_rows": scored,
        "rows_unscored": overall["rows_unscored"],
        "rows_nonfinite": overall["rows_nonfinite"],
        "wins_b_wrong_to_right": wins,
        "losses_c_right_to_wrong": losses,
        "discordant_rows": discordant,
        "discordance_rate": None if undefined else discordant / scored,
        "net_gain_rows": None if undefined else net_gain_rows,
        "net_gain_percentage_points": None if undefined else 100.0 * net_gain_rows / scored,
        "row_uncertainty_interval_pp": overall["paired_change_pp_interval"],
        "one_sided_exact_p_value": None if undefined else exact_sign_test_p_value(wins, losses, "one_sided"),
        "two_sided_exact_mcnemar_p_value": None if undefined else exact_sign_test_p_value(wins, losses, "two_sided"),
        "resampling_unit": resampling_unit,
        "resamples": resamples,
        "seed": seed,
        "assumptions": [
            "Gain is the paired net count b-c over scored paired rows; it is a point estimate for this dataset only.",
            "Row-level interval reflects row resampling (or family resampling when resampling_unit is cluster).",
            "Training-seed variability, when supplied, is a separate quantity and is not added to the row interval.",
        ],
    }
    view["noise_reference"] = _noise_reference_view(
        noise_reference, dataset_id=dataset_id, scored_rows=scored, net_gain_pp=view["net_gain_percentage_points"]
    )
    return view


def _noise_reference_view(
    noise_reference: Mapping[str, Any] | None,
    *,
    dataset_id: str,
    scored_rows: int,
    net_gain_pp: float | None,
) -> dict[str, Any]:
    empty = {"within_seed_repeat_sd_pp": None, "between_seed_sd_pp": None, "gain_exceeds_each_noise_sd": None}
    if noise_reference is None:
        return {"status": STATUS_NO_NOISE_REFERENCE, "reason": "no training-noise reference supplied", **empty}
    reference_dataset = noise_reference.get("dataset_id")
    noise = noise_reference.get("noise_floor")
    if not isinstance(noise, Mapping):
        raise TypeError("noise_reference must contain a noise_floor mapping from summarize_noise_floor")
    if reference_dataset != dataset_id:
        return {
            "status": STATUS_INCOMPARABLE_NOISE_REFERENCE,
            "reason": f"noise reference dataset {reference_dataset!r} differs from {dataset_id!r}; numbers withheld",
            **empty,
        }
    if noise.get("number_of_rows") != scored_rows:
        return {
            "status": STATUS_INCOMPARABLE_NOISE_REFERENCE,
            "reason": f"noise reference has {noise.get('number_of_rows')} rows, comparison has {scored_rows}",
            **empty,
        }
    within_sd_pp = 100.0 * float(noise["within_seed_repeat_sd"])
    between_sd_pp = 100.0 * float(noise["between_seed_sd"])
    exceeds = None if net_gain_pp is None else bool(net_gain_pp > within_sd_pp and net_gain_pp > between_sd_pp)
    return {
        "status": STATUS_DEFINED,
        "reason": "same dataset identity and row count; compared as separate noise sources",
        "within_seed_repeat_sd_pp": within_sd_pp,
        "between_seed_sd_pp": between_sd_pp,
        "gain_exceeds_each_noise_sd": exceeds,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Row file parsing shared by the CLI
# ----------------------------------------------------------------------------------------------------------------------


def paired_rows_from_document(document: Mapping[str, Any]) -> list[PairedRow]:
    """Parse {"rows": [{"row_id", "bucket", "cluster_id", "incumbent", "candidate"}, ...]} into PairedRow objects."""
    if not isinstance(document, Mapping) or not isinstance(document.get("rows"), list):
        raise TypeError('expected an object with a "rows" list')
    parsed: list[PairedRow] = []
    for entry in document["rows"]:
        if not isinstance(entry, Mapping) or "row_id" not in entry:
            raise ValueError(f"each row needs a row_id, got {entry!r}")
        parsed.append(
            PairedRow(
                row_id=str(entry["row_id"]),
                bucket=entry.get("bucket"),
                cluster_id=entry.get("cluster_id"),
                incumbent=entry.get("incumbent"),
                candidate=entry.get("candidate"),
            )
        )
    return parsed


# ----------------------------------------------------------------------------------------------------------------------
# Command line: python -m tools.ffn_observatory.research.statistics <command> ...  (prints JSON)
# ----------------------------------------------------------------------------------------------------------------------


def _read_json(path: str) -> Any:
    import json
    from pathlib import Path

    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description="R116/R117/R120 paired statistics [host]")
    commands = parser.add_subparsers(dest="command", required=True)

    bootstrap = commands.add_parser("bootstrap", help="R116 paired bucket intervals")
    bootstrap.add_argument("--rows", required=True, help='JSON file: {"rows": [...]}')
    bootstrap.add_argument("--unit", choices=RESAMPLING_UNITS, default="row")
    bootstrap.add_argument("--resamples", type=int, default=1000)
    bootstrap.add_argument("--seed", type=int, default=0)
    bootstrap.add_argument("--confidence", type=float, default=95.0)
    bootstrap.add_argument("--min-units", type=int, default=10)
    bootstrap.add_argument("--nonfinite-policy", choices=NONFINITE_POLICIES, default="fail")

    def add_power_arguments(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--gain-pp", type=float, required=True, help="expected net gain, percentage points")
        subparser.add_argument("--discordance", type=float, required=True, help="discordant fraction of rows")
        subparser.add_argument("--alpha", type=float, default=0.05)
        subparser.add_argument("--sidedness", choices=SIDEDNESS_OPTIONS, default="one_sided")
        subparser.add_argument("--net-gain-rule", choices=NET_GAIN_RULES, default="absolute_rows")
        subparser.add_argument("--min-net-gain-rows", type=float, default=5)
        subparser.add_argument("--min-net-gain-rate", type=float, default=0.0)

    power = commands.add_parser("power", help="R117 exact power at one row count")
    add_power_arguments(power)
    power.add_argument("--rows", type=int, required=True)

    sample_size = commands.add_parser("sample-size", help="R117 first grid row count reaching a target power")
    add_power_arguments(sample_size)
    sample_size.add_argument("--target-power", type=float, default=0.8)
    sample_size.add_argument("--max-rows", type=int, default=2000)
    sample_size.add_argument("--grid-step", type=int, default=10)

    effect = commands.add_parser("effect-size", help="R120 paired effect-size view")
    effect.add_argument("--rows", required=True)
    effect.add_argument("--dataset-id", required=True)
    effect.add_argument("--unit", choices=RESAMPLING_UNITS, default="row")
    effect.add_argument("--resamples", type=int, default=1000)
    effect.add_argument("--seed", type=int, default=0)
    effect.add_argument("--noise-reference", default=None, help='JSON: {"dataset_id", "noise_floor"}')

    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "bootstrap":
            result = paired_bucket_bootstrap_intervals(
                paired_rows_from_document(_read_json(arguments.rows)),
                resampling_unit=arguments.unit,
                resamples=arguments.resamples,
                seed=arguments.seed,
                confidence_percent=arguments.confidence,
                minimum_units_per_bucket=arguments.min_units,
                nonfinite_policy=arguments.nonfinite_policy,
            )
        elif arguments.command == "power":
            result = paired_power(
                expected_net_gain_percentage_points=arguments.gain_pp,
                discordance_rate=arguments.discordance,
                number_of_rows=arguments.rows,
                alpha=arguments.alpha,
                sidedness=arguments.sidedness,
                net_gain_rule=arguments.net_gain_rule,
                minimum_net_gain_rows=arguments.min_net_gain_rows,
                minimum_net_gain_rate=arguments.min_net_gain_rate,
            )
        elif arguments.command == "sample-size":
            result = rows_for_target_power(
                expected_net_gain_percentage_points=arguments.gain_pp,
                discordance_rate=arguments.discordance,
                target_power=arguments.target_power,
                alpha=arguments.alpha,
                sidedness=arguments.sidedness,
                net_gain_rule=arguments.net_gain_rule,
                minimum_net_gain_rows=arguments.min_net_gain_rows,
                minimum_net_gain_rate=arguments.min_net_gain_rate,
                max_rows=arguments.max_rows,
                grid_step=arguments.grid_step,
            )
        else:
            noise = _read_json(arguments.noise_reference) if arguments.noise_reference else None
            result = paired_effect_size_view(
                paired_rows_from_document(_read_json(arguments.rows)),
                dataset_id=arguments.dataset_id,
                resampling_unit=arguments.unit,
                resamples=arguments.resamples,
                seed=arguments.seed,
                noise_reference=noise,
            )
    except (ValueError, TypeError, OSError) as error:
        print(json.dumps({"status": "invalid-input", "error": str(error)}), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

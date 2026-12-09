"""Dust update cost estimates and reward traces. Synthetic/host calculations are labelled [host].

Timing measurements cover exactly the callable supplied by the caller. Full-run projections are
always labelled [ESTIMATE] and are linear extrapolations from the measured per-update work.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import fmean, median, stdev
from time import perf_counter
from typing import Any


@dataclass(frozen=True)
class DustCostEstimate:
    """Measured update samples and a declared-workload projection."""

    label: str
    estimate_label: str
    measured_update_seconds: tuple[float, ...]
    mean_update_seconds: float
    median_update_seconds: float
    sample_sd_update_seconds: float | None
    warmup_updates: int
    measured_updates: int
    population_size: int
    tokens_per_update: int
    iterations: int
    evaluation_tokens: int
    estimated_update_work_seconds: float
    estimated_evaluation_seconds: float
    estimated_total_seconds: float
    estimate_model: str = "linear per-token update and evaluation cost"


def estimate_dust_cost(
    update: Callable[[], Any],
    *,
    population_size: int,
    tokens_per_update: int,
    iterations: int,
    evaluation_tokens: int,
    warmup_updates: int = 1,
    measured_updates: int = 5,
    synchronize: Callable[[], Any] | None = None,
    evaluation_seconds_per_token: float | None = None,
) -> DustCostEstimate:
    """Time the configured update path and extrapolate declared update/evaluation work.

    `update` must include the actual work to price (for example perturbation evaluation,
    reward aggregation, and update application). Supply `synchronize` for asynchronous
    accelerators. If no evaluation rate is provided, measured update time is divided by the
    declared population and tokens to form the explicitly estimated evaluation rate.
    """
    counts = {
        "population_size": population_size,
        "tokens_per_update": tokens_per_update,
        "iterations": iterations,
        "measured_updates": measured_updates,
    }
    for name, value in counts.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if isinstance(evaluation_tokens, bool) or not isinstance(evaluation_tokens, int) or evaluation_tokens < 0:
        raise ValueError(f"evaluation_tokens must be a nonnegative integer, got {evaluation_tokens!r}")
    if isinstance(warmup_updates, bool) or not isinstance(warmup_updates, int) or warmup_updates < 0:
        raise ValueError(f"warmup_updates must be a nonnegative integer, got {warmup_updates!r}")
    if evaluation_seconds_per_token is not None and (
        not isfinite(evaluation_seconds_per_token) or evaluation_seconds_per_token < 0
    ):
        raise ValueError("evaluation_seconds_per_token must be finite and nonnegative")

    def sync() -> None:
        if synchronize is not None:
            synchronize()

    for _ in range(warmup_updates):
        update()
    samples: list[float] = []
    for _ in range(measured_updates):
        sync()
        started = perf_counter()
        update()
        sync()
        elapsed = perf_counter() - started
        if not isfinite(elapsed) or elapsed < 0:
            raise ValueError(f"measured update duration must be finite and nonnegative, got {elapsed!r}")
        samples.append(elapsed)

    mean_update = fmean(samples)
    seconds_per_token = evaluation_seconds_per_token
    if seconds_per_token is None:
        seconds_per_token = mean_update / (population_size * tokens_per_update)
    estimated_updates = mean_update * iterations
    estimated_evaluation = seconds_per_token * evaluation_tokens
    return DustCostEstimate(
        label="[host]",
        estimate_label="[ESTIMATE]",
        measured_update_seconds=tuple(samples),
        mean_update_seconds=mean_update,
        median_update_seconds=median(samples),
        sample_sd_update_seconds=stdev(samples) if len(samples) > 1 else None,
        warmup_updates=warmup_updates,
        measured_updates=measured_updates,
        population_size=population_size,
        tokens_per_update=tokens_per_update,
        iterations=iterations,
        evaluation_tokens=evaluation_tokens,
        estimated_update_work_seconds=estimated_updates,
        estimated_evaluation_seconds=estimated_evaluation,
        estimated_total_seconds=estimated_updates + estimated_evaluation,
    )


@dataclass(frozen=True)
class DustRewardTrace:
    """One population's raw per-token reward and importance-weight diagnostics."""

    label: str
    population_id: str
    perturbation_ids: tuple[str, ...]
    token_ids: tuple[str, ...]
    rewards: tuple[tuple[float | None, ...], ...]
    baseline: float | None
    centered_rewards: tuple[tuple[float | None, ...], ...]
    reward_variance: float | None
    variance_status: str
    weights: tuple[float | None, ...]
    effective_sample_size: float | None
    effective_sample_size_status: str


def trace_dust_rewards(
    population_id: str,
    perturbation_ids: Sequence[str],
    token_ids: Sequence[str],
    per_token_rewards: Sequence[Sequence[float | None]],
    *,
    baseline: float | None,
    weights: Sequence[float | None],
) -> DustRewardTrace:
    """Validate aligned rewards and report baseline, variance, weights, and population ESS.

    Missing rewards (`None`) stay missing and are excluded from variance; an observed `0.0`
    remains a real reward. ESS is `(sum w)^2 / sum(w^2)` over observed weights, and rejects
    negative weights instead of transforming signed rewards into weights.
    """
    if not isinstance(population_id, str) or not population_id.strip():
        raise ValueError("population_id must be a nonempty string")
    ids = tuple(perturbation_ids)
    tokens = tuple(token_ids)
    if not ids or any(not isinstance(item, str) or not item.strip() for item in ids):
        raise ValueError("perturbation_ids must contain nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("perturbation_ids must be unique within a population")
    if not tokens or any(not isinstance(item, str) or not item.strip() for item in tokens):
        raise ValueError("token_ids must contain nonempty strings")
    if len(set(tokens)) != len(tokens):
        raise ValueError("token_ids must be unique within a reward trace")
    if len(per_token_rewards) != len(ids):
        raise ValueError("reward rows must match perturbation_ids")
    if len(weights) != len(ids):
        raise ValueError("weights must match perturbation_ids")
    if baseline is not None and not isfinite(baseline):
        raise ValueError("baseline must be finite or None")

    validated_rewards: list[tuple[float | None, ...]] = []
    centered: list[tuple[float | None, ...]] = []
    observed: list[float] = []
    for perturbation_id, row in zip(ids, per_token_rewards, strict=True):
        if len(row) != len(tokens):
            raise ValueError(f"reward row for {perturbation_id!r} must match token_ids")
        checked_row: list[float | None] = []
        centered_row: list[float | None] = []
        for reward in row:
            if reward is None:
                checked_row.append(None)
                centered_row.append(None)
            elif isinstance(reward, bool) or not isinstance(reward, (int, float)) or not isfinite(reward):
                raise ValueError(f"reward values must be finite numbers or None, got {reward!r}")
            else:
                numeric_reward = float(reward)
                checked_row.append(numeric_reward)
                centered_row.append(None if baseline is None else numeric_reward - baseline)
                observed.append(numeric_reward)
        validated_rewards.append(tuple(checked_row))
        centered.append(tuple(centered_row))

    if len(observed) > 1:
        mean_reward = fmean(observed)
        variance = fmean((reward - mean_reward) ** 2 for reward in observed)
        variance_status = "defined" if variance > 0 else "zero_variance"
    elif len(observed) == 1:
        variance = 0.0
        variance_status = "zero_variance"
    else:
        variance = None
        variance_status = "undefined_no_observed_rewards"

    validated_weights: list[float | None] = []
    observed_weights: list[float] = []
    for weight in weights:
        if weight is None:
            validated_weights.append(None)
        elif isinstance(weight, bool) or not isinstance(weight, (int, float)) or not isfinite(weight):
            raise ValueError(f"weights must be finite nonnegative numbers or None, got {weight!r}")
        elif weight < 0:
            raise ValueError(f"weights must be nonnegative, got {weight!r}")
        else:
            numeric_weight = float(weight)
            validated_weights.append(numeric_weight)
            observed_weights.append(numeric_weight)
    weight_sum = sum(observed_weights)
    squared_weight_sum = sum(weight * weight for weight in observed_weights)
    if not observed_weights:
        effective_size = None
        effective_size_status = "undefined_no_observed_weights"
    elif squared_weight_sum == 0:
        effective_size = None
        effective_size_status = "undefined_zero_weight_mass"
    else:
        effective_size = weight_sum * weight_sum / squared_weight_sum
        effective_size_status = "defined"

    return DustRewardTrace(
        label="[host]",
        population_id=population_id,
        perturbation_ids=ids,
        token_ids=tokens,
        rewards=tuple(validated_rewards),
        baseline=None if baseline is None else float(baseline),
        centered_rewards=tuple(centered),
        reward_variance=variance,
        variance_status=variance_status,
        weights=tuple(validated_weights),
        effective_sample_size=effective_size,
        effective_sample_size_status=effective_size_status,
    )

"""E040b token and bucket weights for the training objective [host, pure Python, no torch).

(a) n-gram repetition weight: w = max(floor, 1 / (1 + f)), where f = prior occurrences of the target's n-gram in the batch
    history. The n-gram is the n target tokens ending at this position. "History" means earlier sequences only; occurrences
    inside the current sequence are not counted. A position with fewer than n-1 preceding tokens, or whose n-gram contains
    the padding token, has no evidence: weight 1.0 and f undefined (None). Protected data must never be passed as history.

(b) bucket softmax weights: p_k is uniform over N buckets (the baseline), and q_k is a softmax tilt of the bucket error
    counts e_k: q_k proportional to exp(beta * e_k). Weights are w_k = q_k / p_k = N * q_k, so the arithmetic mean of w is
    exactly 1.0. beta is found by bisection so that KL(q || uniform) equals the declared budget in nats.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

BISECTION_TOLERANCE_ON_BETA = 1e-12
MAXIMUM_BETA_DOUBLINGS = 200


# ---------------------------------------------------------------- (a) n-gram repetition weight

def repetition_weight_from_prior_occurrences(prior_occurrence_count: int, floor: float) -> float:
    if isinstance(prior_occurrence_count, bool) or not isinstance(prior_occurrence_count, int):
        raise TypeError(f"prior_occurrence_count must be an int, got {prior_occurrence_count!r}")
    if prior_occurrence_count < 0:
        raise ValueError(f"prior_occurrence_count must be >= 0, got {prior_occurrence_count}")
    if not (0.0 <= floor <= 1.0):
        raise ValueError(f"floor must lie in [0, 1], got {floor}")
    return max(floor, 1.0 / (1.0 + prior_occurrence_count))


def count_prior_ngram_occurrences(ngram: tuple[int, ...], history_sequences: Sequence[Sequence[int]]) -> int:
    if len(ngram) == 0:
        raise ValueError("ngram must contain at least one token")
    length = len(ngram)
    occurrences = 0
    for sequence in history_sequences:
        for start in range(len(sequence) - length + 1):
            if tuple(sequence[start : start + length]) == tuple(ngram):
                occurrences += 1
    return occurrences


def token_repetition_weights(
    sequence: Sequence[int],
    history_sequences: Sequence[Sequence[int]],
    n: int,
    floor: float,
    padding_token_id: int | None = None,
) -> list[dict]:
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    rows = []
    for position in range(len(sequence)):
        window_start = position - n + 1
        if window_start < 0:
            rows.append({"position": position, "ngram": None, "prior_occurrences": None, "weight": 1.0})
            continue
        ngram = tuple(int(token) for token in sequence[window_start : position + 1])
        if padding_token_id is not None and padding_token_id in ngram:
            rows.append({"position": position, "ngram": ngram, "prior_occurrences": None, "weight": 1.0})
            continue
        prior_occurrences = count_prior_ngram_occurrences(ngram, history_sequences)
        weight = repetition_weight_from_prior_occurrences(prior_occurrences, floor)
        rows.append({"position": position, "ngram": ngram, "prior_occurrences": prior_occurrences, "weight": weight})
    return rows


# ---------------------------------------------------------------- (b) bucket softmax weights

def _validated_error_counts(error_counts: Sequence[float]) -> list[float]:
    values = [float(value) for value in error_counts]
    if len(values) == 0:
        raise ValueError("error_counts must contain at least one bucket")
    for index, value in enumerate(values):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"error_counts[{index}] must be finite and >= 0, got {value}")
    return values


def _tilted_probabilities(error_counts: list[float], beta: float) -> list[float]:
    largest_error = max(error_counts)
    unnormalised = [math.exp(beta * (value - largest_error)) for value in error_counts]
    total = sum(unnormalised)
    return [value / total for value in unnormalised]


def _kl_from_uniform_nats(probabilities: list[float]) -> float:
    bucket_count = len(probabilities)
    return sum(p * math.log(p * bucket_count) for p in probabilities if p > 0.0)


def bucket_weights_at_beta(error_counts: Sequence[float], beta: float) -> list[float]:
    values = _validated_error_counts(error_counts)
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError(f"beta must be finite and >= 0, got {beta}")
    probabilities = _tilted_probabilities(values, beta)
    return [len(values) * p for p in probabilities]


def maximum_reachable_kl_nats(error_counts: Sequence[float]) -> float:
    """Supremum of KL(q || uniform) as beta grows: q concentrates uniformly on the k buckets with the largest error."""
    values = _validated_error_counts(error_counts)
    largest_error = max(values)
    buckets_at_largest_error = sum(1 for value in values if value == largest_error)
    return math.log(len(values) / buckets_at_largest_error)


def bucket_weights_for_kl_budget(error_counts: Sequence[float], kl_budget_nats: float) -> dict:
    values = _validated_error_counts(error_counts)
    if not math.isfinite(kl_budget_nats) or kl_budget_nats < 0.0:
        raise ValueError(f"kl_budget_nats must be finite and >= 0, got {kl_budget_nats}")
    limit_nats = maximum_reachable_kl_nats(values)
    if kl_budget_nats >= limit_nats and kl_budget_nats > 0.0:
        raise ValueError(
            f"kl_budget_nats={kl_budget_nats} is not reachable: the supremum for these error counts is {limit_nats}"
        )

    def kl_at(beta: float) -> float:
        return _kl_from_uniform_nats(_tilted_probabilities(values, beta))

    if kl_budget_nats == 0.0:
        beta = 0.0
    else:
        low_beta, high_beta = 0.0, 1.0
        doublings = 0
        while kl_at(high_beta) < kl_budget_nats:
            high_beta *= 2.0
            doublings += 1
            if doublings > MAXIMUM_BETA_DOUBLINGS:
                raise ValueError(f"no beta reaches kl_budget_nats={kl_budget_nats} numerically")
        while high_beta - low_beta > BISECTION_TOLERANCE_ON_BETA:
            middle_beta = (low_beta + high_beta) / 2.0
            if kl_at(middle_beta) < kl_budget_nats:
                low_beta = middle_beta
            else:
                high_beta = middle_beta
        beta = (low_beta + high_beta) / 2.0

    weights = bucket_weights_at_beta(values, beta)
    return {
        "beta": beta,
        "weights": weights,
        "achieved_kl_nats": kl_at(beta),
        "kl_budget_nats": kl_budget_nats,
        "weight_mean": sum(weights) / len(weights),
    }

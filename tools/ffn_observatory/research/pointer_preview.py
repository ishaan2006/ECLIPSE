"""F68 / R68 pointer-supervision preview (E041b) [host].

Target: for each supervised position, a distribution over its eligible source positions (default uniform over equivalent
valid sources). Positions with no eligible source are excluded explicitly, never normalised to zero or to a fake source.

Objective: coefficient * mean over supervised positions of cross-entropy(target, actual attention). The preview calls the
same function the training objective uses, so the displayed loss is the objective value with no optimizer update and no
mutation of the attention array.
"""

from __future__ import annotations

import math

import numpy as np

ROW_SUM_TOLERANCE = 1e-6
LOG_FLOOR = 1e-12


def _validated_eligible_mask(eligible_mask) -> np.ndarray:
    mask = np.asarray(eligible_mask)
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError(f"eligible mask must be a 2-D boolean array, got shape {mask.shape} dtype {mask.dtype}")
    return mask


def _validated_attention(actual_attention, eligible_mask: np.ndarray) -> np.ndarray:
    attention = np.array(actual_attention, dtype=np.float64, copy=True)
    if attention.shape != eligible_mask.shape:
        raise ValueError(f"attention shape {attention.shape} does not match eligible mask {eligible_mask.shape}")
    if np.any(attention < 0) or not np.all(np.isfinite(attention)):
        raise ValueError("attention must be finite and non-negative")
    supervised = eligible_mask.any(axis=1)
    row_sums = attention[supervised].sum(axis=1)
    if np.any(np.abs(row_sums - 1.0) > ROW_SUM_TOLERANCE):
        raise ValueError(f"supervised attention rows must sum to one, got sums {row_sums.tolist()}")
    return attention


def _validated_coefficient(coefficient: float) -> float:
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError(f"coefficient must be finite and non-negative, got {coefficient}")
    return float(coefficient)


def target_distribution_over_eligible_sources(eligible_mask) -> tuple[np.ndarray, np.ndarray]:
    """Uniform target over eligible sources. Returns (target [P, S], supervised [P]); source-less rows are all zeros."""
    mask = _validated_eligible_mask(eligible_mask)
    supervised = mask.any(axis=1)
    target = np.zeros(mask.shape, dtype=np.float64)
    counts = mask.sum(axis=1)
    target[supervised] = mask[supervised] / counts[supervised, None]
    return target, supervised


def _cross_entropy_per_row(target: np.ndarray, actual_attention: np.ndarray) -> np.ndarray:
    return -np.sum(target * np.log(actual_attention + LOG_FLOOR), axis=1)


def pointer_auxiliary_objective(actual_attention, eligible_mask, *, coefficient: float) -> float:
    mask = _validated_eligible_mask(eligible_mask)
    attention = _validated_attention(actual_attention, mask)
    scale = _validated_coefficient(coefficient)
    target, supervised = target_distribution_over_eligible_sources(mask)
    if not supervised.any():
        raise ValueError("no supervised positions: every row is source-less, so the objective is undefined")
    per_row_loss = _cross_entropy_per_row(target[supervised], attention[supervised])
    return float(scale * per_row_loss.mean())


def preview_pointer_supervision(actual_attention, eligible_mask, *, coefficient: float) -> dict:
    mask = _validated_eligible_mask(eligible_mask)
    attention = _validated_attention(actual_attention, mask)
    scale = _validated_coefficient(coefficient)
    target, supervised = target_distribution_over_eligible_sources(mask)
    if not supervised.any():
        raise ValueError("no supervised positions: every row is source-less, so the objective is undefined")
    supervised_attention = attention[supervised]
    supervised_target = target[supervised]
    per_row_loss = _cross_entropy_per_row(supervised_target, supervised_attention)
    actual_mass_on_eligible = np.sum(supervised_attention * mask[supervised], axis=1)
    return {
        "supervised_positions": np.flatnonzero(supervised).tolist(),
        "source_less_positions_excluded": np.flatnonzero(~supervised).tolist(),
        "target_mass_sums": supervised_target.sum(axis=1).tolist(),
        "actual_mass_on_eligible_sources": actual_mass_on_eligible.tolist(),
        "loss_per_supervised_row": per_row_loss.tolist(),
        "objective_value": float(scale * per_row_loss.mean()),
        "coefficient": scale,
        "measurement_label": "[host]",
    }

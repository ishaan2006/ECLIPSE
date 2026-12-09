"""Quadratic mixture response fit (F90 / R90) [host].

Scheffe quadratic basis over k simplex coordinates: the k linear terms x_i and the k(k-1)/2 cross terms x_i * x_j.
With the simplex constraint sum(x) = 1 this basis has no intercept and no separate square terms. Ridge regularization
applies to every coefficient. The fit reports insufficient evidence when there are fewer runs than basis functions or
when the design matrix is rank deficient. Predictions are predictions until measured.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

SIMPLEX_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Uncertainty:
    prediction: float
    standard_error: float


@dataclass(frozen=True)
class MixtureFit:
    status: str  # "ok" or "insufficient_evidence"
    feature_basis: list[str]
    coefficients: list[float]
    ridge_lambda: float
    rank: int
    condition_number: float
    number_of_runs: int
    residual_standard_deviation: float
    _xtx_inverse: np.ndarray | None
    _components: int

    def _features(self, mixture: Sequence[float]) -> np.ndarray:
        check_on_simplex(mixture, self._components)
        return _design_row(mixture)

    def prediction_at(self, mixture: Sequence[float]) -> float | None:
        if self.status != "ok":
            return None
        return float(self._features(mixture) @ np.asarray(self.coefficients))

    def prediction_with_uncertainty(self, mixture: Sequence[float]) -> Uncertainty:
        if self.status != "ok":
            raise ValueError("insufficient evidence: no prediction is available")
        row = self._features(mixture)
        value = float(row @ np.asarray(self.coefficients))
        variance_factor = float(row @ self._xtx_inverse @ row)
        return Uncertainty(prediction=value,
                           standard_error=math.sqrt(max(0.0, variance_factor)) * self.residual_standard_deviation)


@dataclass(frozen=True)
class MixtureSuggestion:
    mixture: tuple[float, ...]
    predicted_loss: float
    label: str = "prediction_only_requires_measurement"


def check_on_simplex(mixture: Sequence[float], components: int) -> None:
    if len(mixture) != components:
        raise ValueError(f"mixture has {len(mixture)} coordinates, expected {components}")
    if any(value < -SIMPLEX_TOLERANCE for value in mixture):
        raise ValueError(f"mixture coordinates must be non-negative, got {list(mixture)}")
    if abs(sum(mixture) - 1.0) > 1e-6:
        raise ValueError(f"mixture coordinates must sum to 1, got sum {sum(mixture)}")


def _basis_names(components: int) -> list[str]:
    names = [f"x{index + 1}" for index in range(components)]
    names += [f"x{i + 1}*x{j + 1}" for i, j in itertools.combinations(range(components), 2)]
    return names


def _design_row(mixture: Sequence[float]) -> np.ndarray:
    linear = list(mixture)
    cross = [mixture[i] * mixture[j] for i, j in itertools.combinations(range(len(mixture)), 2)]
    return np.asarray(linear + cross, dtype=float)


def fit_quadratic_mixture(mixtures: Sequence[Sequence[float]], losses: Sequence[float], *,
                          ridge_lambda: float) -> MixtureFit:
    if len(mixtures) != len(losses):
        raise ValueError(f"{len(mixtures)} mixtures but {len(losses)} losses")
    if ridge_lambda < 0:
        raise ValueError(f"ridge_lambda must be non-negative, got {ridge_lambda}")
    if not mixtures:
        raise ValueError("at least one archived run is required")
    components = len(mixtures[0])
    for mixture in mixtures:
        check_on_simplex(mixture, components)
    names = _basis_names(components)
    design = np.vstack([_design_row(mixture) for mixture in mixtures])
    target = np.asarray(losses, dtype=float)
    number_of_runs, number_of_features = design.shape
    rank = int(np.linalg.matrix_rank(design))
    singular_values = np.linalg.svd(design, compute_uv=False)
    condition_number = float("inf") if rank < number_of_features else float(singular_values[0] / singular_values[-1])
    if number_of_runs < number_of_features or rank < number_of_features:
        return MixtureFit("insufficient_evidence", names, [], ridge_lambda, rank, condition_number,
                          number_of_runs, float("nan"), None, components)
    gram = design.T @ design + ridge_lambda * np.eye(number_of_features)
    gram_inverse = np.linalg.inv(gram)
    coefficients = gram_inverse @ design.T @ target
    residuals = target - design @ coefficients
    degrees_of_freedom = max(1, number_of_runs - number_of_features)
    residual_sd = float(math.sqrt(float(residuals @ residuals) / degrees_of_freedom))
    return MixtureFit("ok", names, [float(value) for value in coefficients], ridge_lambda, rank,
                      condition_number, number_of_runs, residual_sd, gram_inverse, components)


def simplex_grid(components: int, grid_steps: int) -> Iterator[list[float]]:
    """Every mixture whose coordinates are multiples of 1/grid_steps and sum to 1."""
    if components < 1 or grid_steps < 1:
        raise ValueError("components and grid_steps must be at least 1")

    def recurse(remaining_steps: int, slots_left: int) -> Iterator[list[int]]:
        if slots_left == 1:
            yield [remaining_steps]
            return
        for first in range(remaining_steps + 1):
            for rest in recurse(remaining_steps - first, slots_left - 1):
                yield [first] + rest

    for counts in recurse(grid_steps, components):
        yield [count / grid_steps for count in counts]


def suggest_best_mixture(fit: MixtureFit, *, grid_steps: int) -> MixtureSuggestion:
    """Grid minimum of the predicted loss over the simplex. Refuses to suggest without an ok fit."""
    if fit.status != "ok":
        raise ValueError("insufficient evidence: no mixture can be suggested")
    best_mixture = None
    best_loss = math.inf
    for candidate in simplex_grid(fit._components, grid_steps):
        loss = fit.prediction_at(candidate)
        if loss < best_loss:
            best_loss = loss
            best_mixture = candidate
    return MixtureSuggestion(mixture=tuple(best_mixture), predicted_loss=best_loss)

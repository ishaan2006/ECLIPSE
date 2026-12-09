"""Bounded, same-bank co-activation statistics for eligible observations.

The input to this module is an observation-by-neuron activity matrix. Rows must
already have been filtered to the same eligible observation set for every
selected neuron; marginal aggregates cannot recover joint counts.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import sqrt

import numpy as np

DEFAULT_MAX_SUBSET = 256
DEFAULT_MAX_MATRIX_ENTRIES = 65_536
_INT64_MAX = (1 << 63) - 1


class CoactivationError(ValueError):
    """Invalid co-activation request or incompatible observations."""


def _validate_subset(
    neuron_count: int,
    *,
    max_subset: int,
    max_matrix_entries: int,
    explicit_budget: bool,
) -> None:
    if isinstance(neuron_count, bool) or not isinstance(neuron_count, int) or neuron_count < 1:
        raise CoactivationError("neuron subset must contain at least one neuron")
    if max_subset < 1 or max_matrix_entries < 1:
        raise CoactivationError("subset and matrix budgets must be positive")
    if not explicit_budget and neuron_count > DEFAULT_MAX_SUBSET:
        raise CoactivationError(
            f"subset has {neuron_count} neurons; default maximum is {DEFAULT_MAX_SUBSET}; "
            "supply an explicit higher memory budget to continue"
        )
    if neuron_count > max_subset or neuron_count * neuron_count > max_matrix_entries:
        raise CoactivationError(
            f"subset of {neuron_count} neurons exceeds budget ({max_subset} neurons, "
            f"{max_matrix_entries} matrix entries)"
        )


def _check_bank_ids(bank_ids: Iterable[str] | None, width: int) -> None:
    if bank_ids is None:
        return
    identifiers = tuple(bank_ids)
    if len(identifiers) != width:
        raise CoactivationError("bank_ids must contain one identifier per selected neuron")
    if len(set(identifiers)) > 1:
        raise CoactivationError("cross-bank co-activation is unsupported; select one bank")


def _validate_activity(activity: np.ndarray) -> np.ndarray:
    array = np.asarray(activity)
    if array.ndim != 2:
        raise CoactivationError("activity must be a 2D [observations, neurons] matrix")
    if array.dtype != np.bool_:
        raise CoactivationError("activity matrix must have boolean dtype")
    if array.shape[0] > _INT64_MAX:
        raise OverflowError("observation count exceeds signed int64 range")
    return array


@dataclass(frozen=True)
class PairStatistics:
    """Joint support and association coefficients for one unordered neuron pair."""

    N: int
    n_i: int
    n_j: int
    n_ij: int
    jaccard: float | None
    phi: float | None

    def to_dict(self) -> dict[str, int | float | None]:
        return {
            "N": self.N,
            "n_i": self.n_i,
            "n_j": self.n_j,
            "n_ij": self.n_ij,
            "jaccard": self.jaccard,
            "phi": self.phi,
        }


def _pair_statistics(N: int, n_i: int, n_j: int, n_ij: int) -> PairStatistics:
    union = n_i + n_j - n_ij
    jaccard = n_ij / union if union else None
    # Python integers keep the numerator exact even beyond int64. Convert only
    # the final ratio to float, and scale denominator factors before sqrt so
    # their product cannot overflow a fixed-width integer or float.
    factors = (n_i, N - n_i, n_j, N - n_j)
    if any(factor == 0 for factor in factors):
        phi = None
    else:
        numerator = N * n_ij - n_i * n_j
        denominator = sqrt(float(factors[0]) * float(factors[1])) * sqrt(
            float(factors[2]) * float(factors[3])
        )
        phi = numerator / denominator
    return PairStatistics(N, n_i, n_j, n_ij, jaccard, phi)


@dataclass(frozen=True)
class CoactivationResult:
    """Pair-count matrices and support counts for a selected single-bank subset."""

    bank_id: str | None
    neuron_indices: tuple[int, ...]
    N: int
    n_i: tuple[int, ...]
    n_ij: tuple[tuple[int, ...], ...]

    def pair(self, i: int, j: int) -> PairStatistics:
        """Return statistics for positions within ``neuron_indices``."""
        if not (0 <= i < len(self.n_i) and 0 <= j < len(self.n_i)):
            raise IndexError("pair position is outside the selected subset")
        return _pair_statistics(self.N, self.n_i[i], self.n_i[j], self.n_ij[i][j])

    def to_dict(self) -> dict:
        """Return a JSON-friendly result, including support alongside each coefficient."""
        pairs = []
        for i in range(len(self.neuron_indices)):
            for j in range(i + 1, len(self.neuron_indices)):
                record = self.pair(i, j).to_dict()
                record.update(neuron_i=self.neuron_indices[i], neuron_j=self.neuron_indices[j])
                pairs.append(record)
        return {
            "bank_id": self.bank_id,
            "neuron_indices": list(self.neuron_indices),
            "N": self.N,
            "marginal_counts": list(self.n_i),
            "pairs": pairs,
        }


def analyze_coactivation(
    activity: np.ndarray,
    *,
    neuron_indices: Iterable[int] | None = None,
    bank_id: str | None = None,
    bank_ids: Iterable[str] | None = None,
    max_subset: int = DEFAULT_MAX_SUBSET,
    max_matrix_entries: int = DEFAULT_MAX_MATRIX_ENTRIES,
    explicit_budget: bool = False,
) -> CoactivationResult:
    """Compute exact pair counts from complete eligible boolean observations.

    ``explicit_budget`` is the caller's explicit opt-in to a raised allocation
    budget; the requested ``max_subset`` and ``max_matrix_entries`` still bound
    the dense result. Bank identity is optional for standalone use, but when
    supplied all selected columns must belong to the same bank.
    """
    values = _validate_activity(activity)
    indices = tuple(range(values.shape[1])) if neuron_indices is None else tuple(neuron_indices)
    if any(isinstance(index, bool) or not isinstance(index, int) for index in indices):
        raise CoactivationError("neuron indices must be integers")
    if len(set(indices)) != len(indices):
        raise CoactivationError("neuron indices must be unique")
    if any(index < 0 or index >= values.shape[1] for index in indices):
        raise CoactivationError("neuron index is outside the activity matrix")
    _validate_subset(
        len(indices), max_subset=max_subset, max_matrix_entries=max_matrix_entries,
        explicit_budget=explicit_budget,
    )
    _check_bank_ids(bank_ids, len(indices))
    selected = values[:, indices]
    # Cast before matrix multiplication. NumPy bool/int8 dot products are too
    # narrow for long observation streams and can wrap silently.
    wide = selected.astype(np.int64, copy=False)
    marginals = tuple(int(value) for value in wide.sum(axis=0, dtype=np.int64))
    joint_array = wide.T @ wide
    joint = tuple(tuple(int(value) for value in row) for row in joint_array)
    return CoactivationResult(bank_id, indices, int(values.shape[0]), marginals, joint)


class CoactivationAccumulator:
    """Incremental integer-safe reducer for bounded chunks of eligible activity."""

    def __init__(
        self,
        neuron_indices: Iterable[int],
        *,
        bank_id: str | None = None,
        bank_ids: Iterable[str] | None = None,
        max_subset: int = DEFAULT_MAX_SUBSET,
        max_matrix_entries: int = DEFAULT_MAX_MATRIX_ENTRIES,
        explicit_budget: bool = False,
    ) -> None:
        indices = tuple(neuron_indices)
        _validate_subset(
            len(indices), max_subset=max_subset, max_matrix_entries=max_matrix_entries,
            explicit_budget=explicit_budget,
        )
        _check_bank_ids(bank_ids, len(indices))
        if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in indices):
            raise CoactivationError("neuron indices must be nonnegative integers")
        if len(set(indices)) != len(indices):
            raise CoactivationError("neuron indices must be unique")
        self.neuron_indices = indices
        self.bank_id = bank_id
        self._N = 0
        self._n_i = [0] * len(indices)
        self._n_ij = [[0] * len(indices) for _ in indices]

    def update(self, activity: np.ndarray) -> None:
        """Add one chunk whose columns correspond exactly to configured indices."""
        values = _validate_activity(activity)
        if values.shape[1] != len(self.neuron_indices):
            raise CoactivationError("chunk width does not match configured neuron subset")
        if self._N + values.shape[0] > _INT64_MAX:
            raise OverflowError("observation count exceeds signed int64 range")
        wide = values.astype(np.int64, copy=False)
        marginals = wide.sum(axis=0, dtype=np.int64)
        joint = wide.T @ wide
        self._N += int(values.shape[0])
        for i in range(len(self._n_i)):
            self._n_i[i] += int(marginals[i])
            for j in range(len(self._n_i)):
                self._n_ij[i][j] += int(joint[i, j])

    def result(self) -> CoactivationResult:
        """Return an immutable snapshot of the accumulated exact counts."""
        return CoactivationResult(
            self.bank_id,
            self.neuron_indices,
            self._N,
            tuple(self._n_i),
            tuple(tuple(row) for row in self._n_ij),
        )

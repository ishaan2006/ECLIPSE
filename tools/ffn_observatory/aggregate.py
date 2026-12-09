"""Exact counters, mergeable moments, and the bank reducer (contract F03).

Definitions (see docs/architecture/FFN_OBSERVATORY.md section 3):
- An eligible row is one where the observation (valid & observed) and routing eligibility both hold.
- Activity of a neuron on a row is ``isfinite(a) & (abs(a) > epsilon)`` where ``a`` is the final hidden value
  entering the down projection (post-mask, post-quantization).
- Mean and M2 use Welford/Chan mergeable statistics over finite values, including zeros.
- Counts are checked int64. Overflow raises; it never wraps.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

INT64_MAXIMUM = 2**63 - 1

# Optional stage counters. Each is available only when its input stage was captured.
OPTIONAL_COUNT_NAMES = (
    "selected_count",
    "pre_mask_nonzero_count",
    "masked_nonzero_count",
    "quantization_zero_count",
    "saturation_count",
    "boundary_count",
)
STAGE_VALUE_NAMES = ("pre_mask", "masked", "pre_clamp_codes")

INTEGER_FIELD_NAMES = (
    "finite_count",
    "nonfinite_count",
    "activation_count",
    "positive_count",
    "negative_count",
    "zero_count",
)
FLOAT_SUM_FIELD_NAMES = ("sum_abs", "active_sum", "active_abs_sum")
DEFAULT_HISTOGRAM_BIN_EDGES = (0.0, 0.01, 0.1, 1.0, 10.0, float("inf"))


@dataclass(frozen=True)
class QuantizationSpec:
    """Integer code semantics of a bank's final values. Zero point must be zero for the implemented adapters."""

    scale: float
    code_minimum: int
    code_maximum: int
    zero_point: int = 0
    representation: str = "unsigned_codes"

    def __post_init__(self) -> None:
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError(f"quantization scale must be a positive finite number, got {self.scale!r}")
        if self.code_minimum >= self.code_maximum:
            raise ValueError("code_minimum must be less than code_maximum")
        if self.zero_point != 0:
            raise NotImplementedError("nonzero zero points are not supported by any implemented adapter")

    def to_dict(self) -> dict:
        return {
            "scale": self.scale,
            "code_minimum": self.code_minimum,
            "code_maximum": self.code_maximum,
            "zero_point": self.zero_point,
            "representation": self.representation,
        }


@dataclass
class RouterDiagnostics:
    """Mergeable layer-level routing shares and top-two score diagnostics."""

    expert_count: int
    routing_counts: np.ndarray
    margin_count: int
    margin_mean: float
    margin_m2: float
    margin_sum: float
    margin_squares: float
    endpoint_occupancy: np.ndarray

    def merge(self, other: RouterDiagnostics) -> RouterDiagnostics:
        if self.expert_count != other.expert_count:
            raise ValueError("cannot merge router diagnostics with different expert counts")
        counts = _checked_add_integers(self.routing_counts, other.routing_counts, "routing_counts")
        endpoints = _checked_add_integers(self.endpoint_occupancy, other.endpoint_occupancy, "endpoint_occupancy")
        if self.margin_count > INT64_MAXIMUM - other.margin_count:
            raise OverflowError("int64 overflow while merging margin_count")
        total = self.margin_count + other.margin_count
        if not self.margin_count:
            mean, m2 = other.margin_mean, other.margin_m2
        elif not other.margin_count:
            mean, m2 = self.margin_mean, self.margin_m2
        else:
            difference = other.margin_mean - self.margin_mean
            mean = self.margin_mean + difference * other.margin_count / total
            m2 = self.margin_m2 + other.margin_m2 + difference**2 * self.margin_count * other.margin_count / total
        return RouterDiagnostics(
            self.expert_count, counts, total, mean, m2, self.margin_sum + other.margin_sum,
            self.margin_squares + other.margin_squares, endpoints,
        )

    @property
    def entropy(self) -> float | None:
        total = int(self.routing_counts.sum())
        if total == 0 or self.expert_count <= 1:
            return None
        shares = self.routing_counts[self.routing_counts > 0] / total
        return float(-np.sum(shares * np.log(shares)))


def reduce_router_diagnostics(
    expert_indices: np.ndarray,
    expert_count: int,
    *,
    eligible_mask: np.ndarray | None = None,
    router_logits: np.ndarray | None = None,
) -> RouterDiagnostics:
    """Reduce top-1 routing, softmax-score margins, and exact endpoint occupancy."""
    indices = np.asarray(expert_indices)
    if not np.issubdtype(indices.dtype, np.integer) or expert_count <= 0:
        raise ValueError("expert_indices must be integers and expert_count positive")
    if indices.size and (indices.min() < 0 or indices.max() >= expert_count):
        raise ValueError("expert index outside declared expert range")
    eligible = np.ones(indices.shape, dtype=bool) if eligible_mask is None else np.asarray(eligible_mask)
    if eligible.dtype != np.bool_ or eligible.shape != indices.shape:
        raise ValueError("eligible_mask must be boolean and match expert_indices")
    selected = indices[eligible].astype(np.int64)
    counts = np.bincount(selected, minlength=expert_count).astype(np.int64)
    endpoint_occupancy = np.zeros(expert_count, dtype=np.int64)
    margins = np.empty(0, dtype=np.float64)
    if router_logits is not None:
        logits = np.asarray(router_logits, dtype=np.float64)
        if logits.shape != (*indices.shape, expert_count):
            raise ValueError("router_logits shape must be expert_indices shape plus expert_count")
        selected_logits = logits[eligible]
        if not np.isfinite(selected_logits).all():
            raise ValueError("router logits must be finite")
        if expert_count >= 2:
            top_two = np.partition(selected_logits, -2, axis=-1)[:, -2:]
            margins = top_two[:, 1] - top_two[:, 0]
            winning_experts = selected_logits.argmax(axis=-1)
            endpoint_ties = selected_logits.max(axis=-1) == selected_logits.min(axis=-1)
            endpoint_occupancy = np.bincount(winning_experts[endpoint_ties], minlength=expert_count).astype(np.int64)
    margin_count = int(margins.size)
    mean = float(margins.mean()) if margin_count else float("nan")
    centered = margins - mean if margin_count else margins
    return RouterDiagnostics(
        expert_count, counts, margin_count, mean, float(np.dot(centered, centered)),
        float(margins.sum()), float(np.dot(margins, margins)), endpoint_occupancy,
    )


def _checked_add_integers(left: np.ndarray, right: np.ndarray, field_name: str) -> np.ndarray:
    if np.any(left > INT64_MAXIMUM - right):
        raise OverflowError(f"int64 overflow while merging {field_name}")
    return left + right


@dataclass
class BankAccumulator:
    """Exact state for one bank. Also used for a single batch's delta (one batch is one accumulator)."""

    bank_identifier: str
    neuron_count: int
    epsilon: float
    quantization: QuantizationSpec | None
    bank_opportunities: int
    finite_count: np.ndarray
    nonfinite_count: np.ndarray
    activation_count: np.ndarray
    positive_count: np.ndarray
    negative_count: np.ndarray
    zero_count: np.ndarray
    sum_abs: np.ndarray
    active_sum: np.ndarray
    active_abs_sum: np.ndarray
    mean: np.ndarray
    m2: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    optional_counts: dict[str, np.ndarray] = field(default_factory=dict)
    first_active_ordinal: np.ndarray | None = None
    last_active_ordinal: np.ndarray | None = None
    histogram_bin_edges: tuple[float, ...] | None = None
    histogram_counts: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.bank_opportunities < 0:
            raise ValueError("bank_opportunities cannot be negative")
        for name, array in self.optional_counts.items():
            if name not in OPTIONAL_COUNT_NAMES:
                raise ValueError(f"unknown optional count {name!r}")
            if array.shape != (self.neuron_count,):
                raise ValueError(f"{name} has shape {array.shape}, expected ({self.neuron_count},)")
        if self.optional_counts and self.quantization is None and any(
            name in self.optional_counts for name in ("saturation_count", "boundary_count", "quantization_zero_count")
        ):
            raise ValueError("quantization counters require a QuantizationSpec")
        for name in ("first_active_ordinal", "last_active_ordinal"):
            array = getattr(self, name)
            if array is not None and array.shape != (self.neuron_count,):
                raise ValueError(f"{name} has shape {array.shape}, expected ({self.neuron_count},)")
        if self.histogram_bin_edges is not None:
            if len(self.histogram_bin_edges) < 2 or any(
                left >= right for left, right in pairwise(self.histogram_bin_edges)
            ):
                raise ValueError("histogram_bin_edges must be strictly increasing")
            if self.histogram_counts is None or self.histogram_counts.shape != (
                self.neuron_count, len(self.histogram_bin_edges) - 1
            ):
                raise ValueError("histogram_counts must match neuron count and declared bin edges")
        elif self.histogram_counts is not None:
            raise ValueError("histogram_counts require declared histogram_bin_edges")

    @property
    def available_optional_counts(self) -> tuple[str, ...]:
        return tuple(name for name in OPTIONAL_COUNT_NAMES if name in self.optional_counts)

    @classmethod
    def empty(
        cls,
        bank_identifier: str,
        neuron_count: int,
        epsilon: float,
        quantization: QuantizationSpec | None,
        optional_count_names: tuple[str, ...] = (),
    ) -> BankAccumulator:
        zeros_int = np.zeros(neuron_count, dtype=np.int64)
        zeros_float = np.zeros(neuron_count, dtype=np.float64)
        nan_float = np.full(neuron_count, np.nan, dtype=np.float64)
        return cls(
            bank_identifier=bank_identifier,
            neuron_count=neuron_count,
            epsilon=epsilon,
            quantization=quantization,
            bank_opportunities=0,
            finite_count=zeros_int.copy(),
            nonfinite_count=zeros_int.copy(),
            activation_count=zeros_int.copy(),
            positive_count=zeros_int.copy(),
            negative_count=zeros_int.copy(),
            zero_count=zeros_int.copy(),
            sum_abs=zeros_float.copy(),
            active_sum=zeros_float.copy(),
            active_abs_sum=zeros_float.copy(),
            mean=nan_float.copy(),
            m2=nan_float.copy(),
            minimum=nan_float.copy(),
            maximum=nan_float.copy(),
            optional_counts={name: zeros_int.copy() for name in optional_count_names},
            first_active_ordinal=np.full(neuron_count, -1, dtype=np.int64),
            last_active_ordinal=np.full(neuron_count, -1, dtype=np.int64),
        )

    def merge(self, other: BankAccumulator) -> BankAccumulator:
        """Return a new accumulator equal to observing both inputs' rows. Inputs are not modified."""
        if self.bank_identifier != other.bank_identifier or self.neuron_count != other.neuron_count:
            raise ValueError("cannot merge accumulators for different banks")
        if self.epsilon != other.epsilon:
            raise ValueError("cannot merge accumulators collected with different epsilon")
        if self.quantization != other.quantization:
            raise ValueError("cannot merge accumulators with different quantization semantics")
        if set(self.optional_counts) != set(other.optional_counts):
            raise ValueError("cannot merge accumulators with different optional stage capabilities")

        merged_integers = {
            name: _checked_add_integers(getattr(self, name), getattr(other, name), name)
            for name in INTEGER_FIELD_NAMES
        }
        merged_optional = {
            name: _checked_add_integers(self.optional_counts[name], other.optional_counts[name], name)
            for name in self.optional_counts
        }
        if self.bank_opportunities > INT64_MAXIMUM - other.bank_opportunities:
            raise OverflowError("int64 overflow while merging bank_opportunities")
        merged_sums = {name: getattr(self, name) + getattr(other, name) for name in FLOAT_SUM_FIELD_NAMES}
        if self.histogram_bin_edges != other.histogram_bin_edges:
            raise ValueError("cannot merge accumulators with different histogram bin edges")
        histogram_counts = None
        if self.histogram_bin_edges is not None:
            histogram_counts = _checked_add_integers(self.histogram_counts, other.histogram_counts, "histogram_counts")
        first_left = self.first_active_ordinal if self.first_active_ordinal is not None else np.full(self.neuron_count, -1)
        first_right = other.first_active_ordinal if other.first_active_ordinal is not None else np.full(self.neuron_count, -1)
        last_left = self.last_active_ordinal if self.last_active_ordinal is not None else np.full(self.neuron_count, -1)
        last_right = other.last_active_ordinal if other.last_active_ordinal is not None else np.full(self.neuron_count, -1)
        first_active = np.where(first_left < 0, first_right, np.where(first_right < 0, first_left, np.minimum(first_left, first_right)))
        last_active = np.maximum(last_left, last_right)

        # Chan et al. parallel update, applied per neuron. Empty sides contribute nothing.
        count_left = self.finite_count
        count_right = other.finite_count
        count_total = count_left + count_right
        safe_total = np.maximum(count_total, 1)
        mean_left = np.where(count_left > 0, self.mean, 0.0)
        mean_right = np.where(count_right > 0, other.mean, 0.0)
        m2_left = np.where(count_left > 0, self.m2, 0.0)
        m2_right = np.where(count_right > 0, other.m2, 0.0)
        merged_mean = (count_left * mean_left + count_right * mean_right) / safe_total
        difference = mean_left - mean_right
        merged_m2 = m2_left + m2_right + difference * difference * (count_left * count_right) / safe_total
        has_finite = count_total > 0
        merged_mean = np.where(has_finite, merged_mean, np.nan)
        merged_m2 = np.where(has_finite, merged_m2, np.nan)

        return BankAccumulator(
            bank_identifier=self.bank_identifier,
            neuron_count=self.neuron_count,
            epsilon=self.epsilon,
            quantization=self.quantization,
            bank_opportunities=self.bank_opportunities + other.bank_opportunities,
            **merged_integers,
            **merged_sums,
            mean=merged_mean,
            m2=merged_m2,
            minimum=np.fmin(self.minimum, other.minimum),
            maximum=np.fmax(self.maximum, other.maximum),
            optional_counts=merged_optional,
            first_active_ordinal=first_active,
            last_active_ordinal=last_active,
            histogram_bin_edges=self.histogram_bin_edges,
            histogram_counts=histogram_counts,
        )


def reduce_bank_observation(
    final_values: np.ndarray,
    eligible_mask: np.ndarray,
    *,
    bank_identifier: str,
    epsilon: float,
    quantization: QuantizationSpec | None = None,
    selection_mask: np.ndarray | None = None,
    stage_values: Mapping[str, np.ndarray] | None = None,
    observation_ordinals: np.ndarray | None = None,
    histogram_bin_edges: tuple[float, ...] | None = None,
    allow_nonfinite: bool = False,
    ordinal_offset: int = 0,
) -> BankAccumulator:
    """Reduce one bank's eligible rows into one batch accumulator.

    final_values: [B, T, N] final hidden values entering the down projection (float64 after conversion).
    eligible_mask: [B, T] bool, already combining observation and routed-expert eligibility.
    selection_mask: [B, T, N] bool actual top-k membership, or None when no selection was applied.
    stage_values: optional "pre_mask", "masked" (float, [B, T, N]) and "pre_clamp_codes" (float codes).
    """
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError(f"epsilon must be a finite nonnegative number, got {epsilon!r}")
    values = np.asarray(final_values, dtype=np.float64)
    eligible = np.asarray(eligible_mask)
    if values.ndim != 3:
        raise ValueError(f"final_values must have shape [B, T, N], got {values.shape}")
    if eligible.dtype != np.bool_ or eligible.shape != values.shape[:2]:
        raise ValueError(f"eligible_mask must be bool with shape {values.shape[:2]}, got {eligible.shape}")
    neuron_count = int(values.shape[2])
    stage_values = dict(stage_values or {})
    unknown_stages = set(stage_values) - set(STAGE_VALUE_NAMES)
    if unknown_stages:
        raise ValueError(f"unknown stage values {sorted(unknown_stages)}")
    if "pre_clamp_codes" in stage_values and quantization is None:
        raise ValueError("pre_clamp_codes supplied for a bank without quantization semantics")

    selected_values = values[eligible]  # [N_eligible, neuron_count]
    finite = np.isfinite(selected_values)
    if not allow_nonfinite and not np.all(finite):
        raise ValueError("nonfinite final values require allow_nonfinite=True")
    safe = np.where(finite, selected_values, 0.0)
    active = finite & (np.abs(safe) > epsilon)

    finite_count = finite.sum(axis=0, dtype=np.int64)
    nonfinite_count = (~finite).sum(axis=0, dtype=np.int64)
    activation_count = active.sum(axis=0, dtype=np.int64)
    positive_count = (finite & (safe > 0)).sum(axis=0, dtype=np.int64)
    negative_count = (finite & (safe < 0)).sum(axis=0, dtype=np.int64)
    zero_count = (finite & (safe == 0)).sum(axis=0, dtype=np.int64)

    sum_abs = np.abs(safe).sum(axis=0)
    active_sum = np.where(active, safe, 0.0).sum(axis=0)
    active_abs_sum = np.where(active, np.abs(safe), 0.0).sum(axis=0)

    has_finite = finite_count > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(has_finite, safe.sum(axis=0) / np.maximum(finite_count, 1), np.nan)
        centered = np.where(finite, safe - np.where(has_finite, mean, 0.0), 0.0)
        m2 = np.where(has_finite, (centered * centered).sum(axis=0), np.nan)
        # An unvisited routed expert has no eligible rows. Give the reduction
        # identities explicitly so this correctly yields unavailable moments.
        minimum = np.where(has_finite, np.where(finite, safe, np.inf).min(axis=0, initial=np.inf), np.nan)
        maximum = np.where(has_finite, np.where(finite, safe, -np.inf).max(axis=0, initial=-np.inf), np.nan)

    optional_counts: dict[str, np.ndarray] = {}
    if selection_mask is not None:
        selection = np.asarray(selection_mask)
        if selection.dtype != np.bool_ or selection.shape != values.shape:
            raise ValueError("selection_mask must be bool with the same shape as final_values")
        optional_counts["selected_count"] = selection[eligible].sum(axis=0, dtype=np.int64)

    if "pre_mask" in stage_values:
        pre_mask = _stage_array(stage_values["pre_mask"], values.shape, "pre_mask")[eligible]
        pre_finite = np.isfinite(pre_mask)
        optional_counts["pre_mask_nonzero_count"] = (pre_finite & (pre_mask != 0)).sum(axis=0, dtype=np.int64)

    if "masked" in stage_values:
        masked = _stage_array(stage_values["masked"], values.shape, "masked")[eligible]
        masked_finite = np.isfinite(masked)
        masked_nonzero = masked_finite & (masked != 0)
        optional_counts["masked_nonzero_count"] = masked_nonzero.sum(axis=0, dtype=np.int64)
        if quantization is not None:
            optional_counts["quantization_zero_count"] = (masked_nonzero & finite & (safe == 0)).sum(
                axis=0, dtype=np.int64
            )

    if quantization is not None:
        final_codes = np.rint(safe * quantization.scale)
        boundary = finite & ((final_codes == quantization.code_minimum) | (final_codes == quantization.code_maximum))
        optional_counts["boundary_count"] = boundary.sum(axis=0, dtype=np.int64)
        if "pre_clamp_codes" in stage_values:
            pre_codes = _stage_array(stage_values["pre_clamp_codes"], values.shape, "pre_clamp_codes")[eligible]
            pre_finite = np.isfinite(pre_codes)
            outside = pre_finite & ((pre_codes < quantization.code_minimum) | (pre_codes > quantization.code_maximum))
            optional_counts["saturation_count"] = outside.sum(axis=0, dtype=np.int64)

    first_active = last_active = None
    if observation_ordinals is None and ordinal_offset:
        observation_ordinals = np.arange(eligible.size, dtype=np.int64).reshape(eligible.shape) + ordinal_offset
    elif observation_ordinals is not None and ordinal_offset:
        observation_ordinals = np.asarray(observation_ordinals, dtype=np.int64) + ordinal_offset
    if observation_ordinals is not None:
        ordinals = np.asarray(observation_ordinals)
        if ordinals.shape != eligible.shape or not np.issubdtype(ordinals.dtype, np.integer):
            raise ValueError("observation_ordinals must be an integer array matching eligible_mask")
        selected_ordinals = np.broadcast_to(ordinals[..., None], values.shape)[eligible]
        first_active = np.full(neuron_count, -1, dtype=np.int64)
        last_active = np.full(neuron_count, -1, dtype=np.int64)
        for neuron_index in range(neuron_count):
            active_ordinals = selected_ordinals[active[:, neuron_index], neuron_index]
            if active_ordinals.size:
                first_active[neuron_index] = active_ordinals.min()
                last_active[neuron_index] = active_ordinals.max()

    histogram_counts = None
    if histogram_bin_edges is not None:
        edges = tuple(float(edge) for edge in histogram_bin_edges)
        if len(edges) < 2 or any(not np.isfinite(edge) for edge in edges[:-1]) or edges[-1] != float("inf"):
            raise ValueError("histogram edges must be finite except for a final +inf edge")
        if any(left >= right for left, right in pairwise(edges)):
            raise ValueError("histogram edges must be strictly increasing")
        histogram_counts = np.zeros((neuron_count, len(edges) - 1), dtype=np.int64)
        magnitudes = np.abs(selected_values)
        for neuron_index in range(neuron_count):
            finite_magnitudes = magnitudes[finite[:, neuron_index], neuron_index]
            histogram_counts[neuron_index] = np.histogram(finite_magnitudes, bins=edges)[0]

    return BankAccumulator(
        bank_identifier=bank_identifier,
        neuron_count=neuron_count,
        epsilon=float(epsilon),
        quantization=quantization,
        bank_opportunities=int(eligible.sum()),
        finite_count=finite_count,
        nonfinite_count=nonfinite_count,
        activation_count=activation_count,
        positive_count=positive_count,
        negative_count=negative_count,
        zero_count=zero_count,
        sum_abs=sum_abs,
        active_sum=active_sum,
        active_abs_sum=active_abs_sum,
        mean=mean,
        m2=m2,
        minimum=minimum,
        maximum=maximum,
        optional_counts=optional_counts,
        first_active_ordinal=first_active,
        last_active_ordinal=last_active,
        histogram_bin_edges=tuple(histogram_bin_edges) if histogram_bin_edges is not None else None,
        histogram_counts=histogram_counts,
    )


def _stage_array(array: np.ndarray, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    converted = np.asarray(array, dtype=np.float64)
    if converted.shape != expected_shape:
        raise ValueError(f"stage {name} has shape {converted.shape}, expected {expected_shape}")
    return converted

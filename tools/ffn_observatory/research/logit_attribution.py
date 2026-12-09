"""R10 direct logit attribution: additive residual components with fixed-normaliser logit reconstruction.

Decomposition at one forward pass (describes this pass; it is not a causal effect):

1. The final residual r is the sum of captured increments c_i (embedding, layer embeddings, mixers, FFNs).
2. The final RMSNorm is a fixed normaliser s = 1 / sqrt(mean(r^2) + eps), computed from the actual residual.
   Each component's normalised contribution is u_i = c_i * s * g (g = norm weight). Sum_i u_i equals the captured
   normalised state, up to float rounding (reported as ``normaliser_identity_max_abs_error``).
3. Each head is affine in the normalised state: logit = W h + b, with W the effective (dequantised, when QAT is on)
   weight actually used by the forward pass. Component terms are W_row . u_i.
4. For the class-factored head, token v = 32 * c + t has logit class[c] + token[v]. Each component term is split
   into a class part (W_class[c] . u_i) and a within-class token part (W_token[v] . u_i). For a gold/wrong pair in the
   same class, the class parts cancel exactly.
5. Terms that are not component-additive are reported separately, never distributed: head bias (``None`` with status
   ``absent_by_architecture`` when the head has no bias) and the copy-operator boost gate * scalar * presence, where
   the gate is evaluated from the actual normalised state.
6. ``remainder = observed_logit - (components + bias + copy boost)`` is reported explicitly. It should be float
   rounding only; any larger value is visible and fails ``assert_reconstruction_within_tolerance``.

Quantisation: fake-quantised rounding happens inside each captured increment (minGRU, attention, FFN), and the head
uses the same dequantised weights in both the forward pass and this decomposition. No separate quantisation term
exists at this site, and the report says so instead of inventing one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from tools.ffn_observatory.research.component_capture import (
    DEFAULT_TRACE_BYTE_BUDGET,
    ComponentRegistry,
    ComponentTrace,
    component_capture,
)

RECONSTRUCTION_ABSOLUTE_TOLERANCE = 1e-4
"""Declared tolerance in logit units for float32 forward passes (captured tensors are reduced in float64)."""

CLASS_FACTORED_CLASS_COUNT = 32
CLASS_FACTORED_TOKENS_PER_CLASS = 32

BIAS_STATUS_PRESENT = "present"
BIAS_STATUS_ABSENT_BY_ARCHITECTURE = "absent_by_architecture"
COPY_STATUS_PRESENT = "present"
COPY_STATUS_ABSENT_BY_ARCHITECTURE = "absent_by_architecture"
CLASS_PART_STATUS_CLASS_FACTORED = "class_factored"
CLASS_PART_STATUS_NOT_CLASS_FACTORED = "not_class_factored"
QUANTISATION_REMAINDER_STATUS = "inside_components_and_head_weights_no_separate_term"
NORMALISER_STATUS = "fixed_normaliser_from_actual_residual"


class ReconstructionToleranceError(AssertionError):
    """Component terms plus bias, copy boost and remainder do not reproduce the observed logit."""


@dataclass(frozen=True)
class ComponentLogitTerm:
    site_id: str
    total: float
    class_part: float | None
    token_part: float
    class_part_status: str


@dataclass(frozen=True)
class TokenLogitAttribution:
    position: int
    target_token_id: int
    class_index: int | None
    observed_logit: float
    components: dict[str, ComponentLogitTerm]
    bias: float | None
    bias_status: str
    copy_boost: float | None
    copy_status: str
    reconstructed_logit: float
    remainder: float
    tolerance: float
    quantisation_status: str = QUANTISATION_REMAINDER_STATUS
    normaliser_status: str = NORMALISER_STATUS

    @property
    def within_tolerance(self) -> bool:
        return abs(self.remainder) <= self.tolerance

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "target_token_id": self.target_token_id,
            "class_index": self.class_index,
            "observed_logit": self.observed_logit,
            "components": {
                site_id: {
                    "total": term.total,
                    "class_part": term.class_part,
                    "token_part": term.token_part,
                    "class_part_status": term.class_part_status,
                }
                for site_id, term in self.components.items()
            },
            "bias": self.bias,
            "bias_status": self.bias_status,
            "copy_boost": self.copy_boost,
            "copy_status": self.copy_status,
            "reconstructed_logit": self.reconstructed_logit,
            "remainder": self.remainder,
            "tolerance": self.tolerance,
            "within_tolerance": self.within_tolerance,
            "quantisation_status": self.quantisation_status,
            "normaliser_status": self.normaliser_status,
        }


@dataclass(frozen=True)
class MarginAttribution:
    position: int
    gold_token_id: int
    wrong_token_id: int
    same_class: bool | None
    observed_margin: float
    component_margins: dict[str, float]
    class_part_margins: dict[str, float] | None
    bias_margin: float | None
    copy_margin: float | None
    remainder_margin: float

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "gold_token_id": self.gold_token_id,
            "wrong_token_id": self.wrong_token_id,
            "same_class": self.same_class,
            "observed_margin": self.observed_margin,
            "component_margins": dict(self.component_margins),
            "class_part_margins": None if self.class_part_margins is None else dict(self.class_part_margins),
            "bias_margin": self.bias_margin,
            "copy_margin": self.copy_margin,
            "remainder_margin": self.remainder_margin,
        }


@dataclass(frozen=True)
class AttributionReport:
    architecture_id: str
    tolerance: float
    normaliser_identity_max_abs_error: float
    residual_identity_max_abs_error: float
    rows: tuple[TokenLogitAttribution, ...] = field(default_factory=tuple)

    def max_abs_remainder(self) -> float:
        return max((abs(row.remainder) for row in self.rows), default=0.0)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "architecture_id": self.architecture_id,
            "tolerance": self.tolerance,
            "normaliser_identity_max_abs_error": self.normaliser_identity_max_abs_error,
            "residual_identity_max_abs_error": self.residual_identity_max_abs_error,
            "max_abs_remainder": self.max_abs_remainder(),
            "rows": [row.to_json_dict() for row in self.rows],
        }


def assert_reconstruction_within_tolerance(report: AttributionReport) -> None:
    """Fail closed when any row's remainder exceeds the declared tolerance."""
    for row in report.rows:
        if not row.within_tolerance:
            raise ReconstructionToleranceError(
                f"position {row.position} token {row.target_token_id}: remainder {row.remainder:.6g} exceeds "
                f"tolerance {row.tolerance:.6g}; the decomposition does not account for the observed logit"
            )


def _effective_weight_float64(linear: nn.Module) -> torch.Tensor:
    """Weight the forward pass really uses: dequantised codes for QAT power-of-two layers, raw weight otherwise."""
    quantised = getattr(linear, "quantized_int8_weight_and_shift", None)
    if quantised is not None and getattr(linear, "qat", False):
        codes, shift = quantised()
        return codes.detach().double() / float(1 << shift)
    return linear.weight.detach().double()


def _bias_float64(linear: nn.Module) -> torch.Tensor | None:
    bias = getattr(linear, "bias", None)
    if bias is None:
        return None
    return bias.detach().double()


def _normaliser_epsilon(norm: nn.Module, dtype: torch.dtype) -> float:
    eps = getattr(norm, "eps", None)
    return float(torch.finfo(dtype).eps) if eps is None else float(eps)


def decompose_logits_from_trace(
    trace: ComponentTrace,
    registry: ComponentRegistry,
    token_ids: torch.Tensor,
    observed_logits: torch.Tensor,
    queries: Sequence[tuple[int, int]],
    *,
    tolerance: float = RECONSTRUCTION_ABSOLUTE_TOLERANCE,
) -> AttributionReport:
    """Decompose observed logits for (position, target_token_id) queries using a captured trace."""
    if trace.final_residual is None or trace.final_norm_output is None:
        raise ValueError("trace has no final-norm capture; run the forward pass inside component_capture")
    if token_ids.dim() != 2 or token_ids.shape[0] != 1:
        raise ValueError(f"logit attribution supports token_ids of shape [1, T]; got {tuple(token_ids.shape)}")
    if observed_logits.dim() != 3 or observed_logits.shape[0] != 1:
        raise ValueError(f"observed_logits must have shape [1, T, V]; got {tuple(observed_logits.shape)}")
    sequence_length = int(token_ids.shape[1])
    vocabulary_size = int(observed_logits.shape[2])
    if tuple(observed_logits.shape[:2]) != (1, sequence_length):
        raise ValueError("observed_logits sequence length does not match token_ids")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    missing_sites = sorted(set(registry.sites) - set(trace.increments))
    if missing_sites:
        raise ValueError(
            f"partial trace: the decomposition needs every residual increment, missing {missing_sites}; "
            "capture with site_ids=None"
        )
    head = registry.head
    class_factored = head.class_head is not None and head.token_head is not None
    if class_factored and vocabulary_size != CLASS_FACTORED_CLASS_COUNT * CLASS_FACTORED_TOKENS_PER_CLASS:
        raise ValueError("class-factored head requires a vocabulary of 1024 (32 classes x 32 tokens)")
    if not class_factored and head.dense_head is None:
        raise ValueError("registry declares no output head")

    with torch.no_grad():
        residual = trace.final_residual[0].double()  # [T, W]
        normalised_state = trace.final_norm_output[0].double()  # [T, W]
        eps = _normaliser_epsilon(head.final_norm, trace.final_residual.dtype)
        normaliser = torch.rsqrt(residual.pow(2).mean(dim=-1, keepdim=True) + eps)  # [T, 1], fixed per position
        norm_weight = getattr(head.final_norm, "weight", None)
        gain = torch.ones(residual.shape[-1], dtype=torch.float64) if norm_weight is None else norm_weight.detach().double()

        site_ids = tuple(sorted(trace.increments))
        normalised_components = {
            site_id: trace.increments[site_id][0].double() * normaliser * gain for site_id in site_ids
        }
        if not site_ids:
            raise ValueError("registry declares no residual increment sites to decompose")
        component_sum = torch.stack(list(normalised_components.values())).sum(dim=0)
        normaliser_error = float((component_sum - normalised_state).abs().max().item())
        residual_sum = torch.stack([trace.increments[s][0].double() for s in site_ids]).sum(dim=0)
        residual_error = float((residual_sum - residual).abs().max().item())

        if class_factored:
            class_weight = _effective_weight_float64(head.class_head)  # [32, W]
            token_weight = _effective_weight_float64(head.token_head)  # [1024, W]
            class_bias = _bias_float64(head.class_head)
            token_bias = _bias_float64(head.token_head)
            bias_present = class_bias is not None or token_bias is not None
        else:
            dense_weight = _effective_weight_float64(head.dense_head)  # [V, W]
            dense_bias = _bias_float64(head.dense_head)
            bias_present = dense_bias is not None

        copy_gate_values = None
        if head.copy_gate is not None:
            copy_gate_values = torch.sigmoid(head.copy_gate(trace.final_norm_output)).double()[0, :, 0]

        rows: list[TokenLogitAttribution] = []
        for position, target in queries:
            if not (0 <= position < sequence_length):
                raise ValueError(f"query position {position} is outside [0, {sequence_length})")
            if not (0 <= target < vocabulary_size):
                raise ValueError(f"target token {target} is outside [0, {vocabulary_size})")
            observed = float(observed_logits[0, position, target].double().item())
            components: dict[str, ComponentLogitTerm] = {}
            total_component = 0.0
            if class_factored:
                class_index = target // CLASS_FACTORED_TOKENS_PER_CLASS
                for site_id in site_ids:
                    state_term = normalised_components[site_id][position]
                    class_part = float(class_weight[class_index] @ state_term)
                    token_part = float(token_weight[target] @ state_term)
                    components[site_id] = ComponentLogitTerm(
                        site_id, class_part + token_part, class_part, token_part, CLASS_PART_STATUS_CLASS_FACTORED
                    )
                    total_component += class_part + token_part
                bias_value = None
                if bias_present:
                    bias_value = float(
                        (class_bias[class_index] if class_bias is not None else 0.0)
                        + (token_bias[target] if token_bias is not None else 0.0)
                    )
            else:
                class_index = None
                for site_id in site_ids:
                    state_term = normalised_components[site_id][position]
                    dense_part = float(dense_weight[target] @ state_term)
                    components[site_id] = ComponentLogitTerm(
                        site_id, dense_part, None, dense_part, CLASS_PART_STATUS_NOT_CLASS_FACTORED
                    )
                    total_component += dense_part
                bias_value = float(dense_bias[target]) if dense_bias is not None else None

            bias_status = BIAS_STATUS_PRESENT if bias_present else BIAS_STATUS_ABSENT_BY_ARCHITECTURE
            if bias_present:
                bias_contribution = bias_value
            else:
                bias_value = None
                bias_contribution = 0.0

            if copy_gate_values is None:
                copy_boost = None
                copy_status = COPY_STATUS_ABSENT_BY_ARCHITECTURE
                copy_contribution = 0.0
            else:
                presence = 1.0 if int((token_ids[0, : position + 1] == target).sum().item()) > 0 else 0.0
                copy_boost = float(copy_gate_values[position] * head.copy_operator_scalar * presence)
                copy_status = COPY_STATUS_PRESENT
                copy_contribution = copy_boost

            reconstructed = total_component + bias_contribution + copy_contribution
            rows.append(
                TokenLogitAttribution(
                    position=position,
                    target_token_id=target,
                    class_index=class_index,
                    observed_logit=observed,
                    components=components,
                    bias=bias_value,
                    bias_status=bias_status,
                    copy_boost=copy_boost,
                    copy_status=copy_status,
                    reconstructed_logit=reconstructed,
                    remainder=observed - reconstructed,
                    tolerance=float(tolerance),
                )
            )
    return AttributionReport(
        architecture_id=registry.architecture_id,
        tolerance=float(tolerance),
        normaliser_identity_max_abs_error=normaliser_error,
        residual_identity_max_abs_error=residual_error,
        rows=tuple(rows),
    )


def attribute_logits(
    model: nn.Module,
    registry: ComponentRegistry,
    token_ids: torch.Tensor,
    queries: Sequence[tuple[int, int]],
    *,
    byte_budget: int = DEFAULT_TRACE_BYTE_BUDGET,
    tolerance: float = RECONSTRUCTION_ABSOLUTE_TOLERANCE,
) -> AttributionReport:
    """Run one capture forward pass and decompose the logits for the requested (position, token) queries."""
    if not queries:
        raise ValueError("queries must name at least one (position, target_token_id) pair")
    with component_capture(model, registry, byte_budget=byte_budget) as trace:
        observed_logits = model(token_ids)
    return decompose_logits_from_trace(
        trace, registry, token_ids, observed_logits, queries, tolerance=tolerance
    )


def attribute_margin(gold: TokenLogitAttribution, wrong: TokenLogitAttribution) -> MarginAttribution:
    """Gold-minus-wrong margin split into component, bias, copy and remainder parts (same position required)."""
    if gold.position != wrong.position:
        raise ValueError("margin attribution requires rows at the same position")
    if set(gold.components) != set(wrong.components):
        raise ValueError("margin attribution requires identical component sites in both rows")
    same_class = None if gold.class_index is None or wrong.class_index is None else gold.class_index == wrong.class_index
    component_margins = {
        site_id: gold.components[site_id].total - wrong.components[site_id].total for site_id in gold.components
    }
    class_margins = None
    if gold.class_index is not None and wrong.class_index is not None:
        class_margins = {
            site_id: (gold.components[site_id].class_part or 0.0) - (wrong.components[site_id].class_part or 0.0)
            for site_id in gold.components
        }
    bias_margin = None
    if gold.bias is not None and wrong.bias is not None:
        bias_margin = gold.bias - wrong.bias
    copy_margin = None
    if gold.copy_boost is not None and wrong.copy_boost is not None:
        copy_margin = gold.copy_boost - wrong.copy_boost
    observed_margin = gold.observed_logit - wrong.observed_logit
    explained = sum(component_margins.values()) + (bias_margin or 0.0) + (copy_margin or 0.0)
    return MarginAttribution(
        position=gold.position,
        gold_token_id=gold.target_token_id,
        wrong_token_id=wrong.target_token_id,
        same_class=same_class,
        observed_margin=observed_margin,
        component_margins=component_margins,
        class_part_margins=class_margins,
        bias_margin=bias_margin,
        copy_margin=copy_margin,
        remainder_margin=observed_margin - explained,
    )

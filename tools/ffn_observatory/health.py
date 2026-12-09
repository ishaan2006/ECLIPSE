"""Run and bank health summaries derived from exact Observatory aggregates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .aggregate import BankAccumulator, RouterDiagnostics


@dataclass(frozen=True)
class HealthRules:
    """Versioned heuristic thresholds; these are diagnostics, not validated failure criteria."""

    version: str = "1.0"
    minimum_layer_observations: int = 1_000
    minimum_bank_observations: int = 100
    low_routing_share: float = 0.01
    saturation_rate: float = 0.05
    quantization_loss_rate: float = 0.25

    def __post_init__(self) -> None:
        if not self.version:
            raise ValueError("rules version must be nonempty")
        if self.minimum_layer_observations < 0 or self.minimum_bank_observations < 0:
            raise ValueError("minimum observation thresholds must be nonnegative")
        for name in ("low_routing_share", "saturation_rate", "quantization_loss_rate"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a finite rate in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "minimum_layer_observations": self.minimum_layer_observations,
            "minimum_bank_observations": self.minimum_bank_observations,
            "low_routing_share": self.low_routing_share,
            "saturation_rate": self.saturation_rate,
            "quantization_loss_rate": self.quantization_loss_rate,
        }


def _int(value: Any) -> int:
    return int(value)


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator > 0 else None


def _rule(
    *, name: str, threshold: float, comparator: str, numerator: int, denominator: int,
    sample_coverage: int, minimum_coverage: int, available: bool = True,
) -> dict[str, Any]:
    rate = _rate(numerator, denominator)
    sufficient = sample_coverage >= minimum_coverage
    if not available:
        status = "unavailable"
    elif rate is None:
        status = "unknown_zero_denominator"
    elif not sufficient:
        status = "suppressed_low_coverage"
    else:
        tripped = rate < threshold if comparator == "<" else rate > threshold
        status = "alert" if tripped else "ok"
    return {
        "rule": name,
        "comparison": comparator,
        "threshold": threshold,
        "sample_coverage": sample_coverage,
        "minimum_coverage": minimum_coverage,
        "numerator": numerator,
        "denominator": denominator,
        "rate": rate,
        "status": status,
    }


def summarize_bank(accumulator: BankAccumulator, *, rules: HealthRules | None = None) -> dict[str, Any]:
    """Summarize observed/unvisited neurons and available diagnostic counters for one bank."""
    configured = rules or HealthRules()
    opportunities = _int(accumulator.bank_opportunities)
    inactive = [
        index for index, count in enumerate(accumulator.activation_count)
        if opportunities > 0 and _int(count) == 0
    ]
    neuron_reports = []
    for index in range(accumulator.neuron_count):
        activation_count = _int(accumulator.activation_count[index])
        neuron_reports.append({
            "neuron_index": index,
            "activation_count": activation_count,
            "opportunities": opportunities,
            "conditional_rate": _rate(activation_count, opportunities),
            "inactive_observed": opportunities > 0 and activation_count == 0,
            "visited": opportunities > 0,
        })

    optional = accumulator.optional_counts
    saturation = None
    if "saturation_count" in optional:
        saturation_counts = optional["saturation_count"]
        saturated = sum(_int(v) for v in saturation_counts)
        # Saturation is defined over finite pre-clamp opportunities. If capture supplied no
        # per-neuron finite count for that stage, finite final values are the available proxy.
        finite_eligible = sum(_int(v) for v in accumulator.finite_count)
        saturation = {
            "numerator": saturated,
            "denominator": finite_eligible,
            "rate": _rate(saturated, finite_eligible),
        }
    quantization_loss = None
    if "quantization_zero_count" in optional and "masked_nonzero_count" in optional:
        quantized_to_zero = sum(_int(v) for v in optional["quantization_zero_count"])
        masked_nonzero = sum(_int(v) for v in optional["masked_nonzero_count"])
        quantization_loss = {
            "numerator": quantized_to_zero,
            "denominator": masked_nonzero,
            "rate": _rate(quantized_to_zero, masked_nonzero),
        }

    rules_report = {
        "saturation": _rule(
            name="finite_saturation_rate", threshold=configured.saturation_rate, comparator=">",
            numerator=saturation["numerator"] if saturation else 0,
            denominator=saturation["denominator"] if saturation else 0,
            sample_coverage=opportunities, minimum_coverage=configured.minimum_bank_observations,
            available=saturation is not None,
        ),
        "quantization_loss": _rule(
            name="quantization_loss_rate", threshold=configured.quantization_loss_rate, comparator=">",
            numerator=quantization_loss["numerator"] if quantization_loss else 0,
            denominator=quantization_loss["denominator"] if quantization_loss else 0,
            sample_coverage=opportunities, minimum_coverage=configured.minimum_bank_observations,
            available=quantization_loss is not None,
        ),
    }
    return {
        "bank_identifier": accumulator.bank_identifier,
        "opportunities": opportunities,
        "visited": opportunities > 0,
        "inactive_observed_neuron_indices": inactive,
        "inactive_observed_neuron_count": len(inactive),
        "neurons": neuron_reports,
        "saturation": saturation,
        "quantization_loss": quantization_loss,
        "rules": rules_report,
    }


def summarize_run(
    layer_opportunities: Mapping[int, int],
    router_diagnostics: Mapping[int, RouterDiagnostics],
    bank_accumulators: Mapping[str, BankAccumulator],
    *,
    rules: HealthRules | None = None,
) -> dict[str, Any]:
    """Build a run-level health report from merged layer/router/bank aggregates."""
    configured = rules or HealthRules()
    layers: dict[str, Any] = {}
    for layer_index in sorted(set(layer_opportunities) | set(router_diagnostics)):
        opportunities = _int(layer_opportunities.get(layer_index, 0))
        router = router_diagnostics.get(layer_index)
        experts = router.expert_count if router is not None else 0
        counts = router.routing_counts if router is not None else np.zeros(experts, dtype=np.int64)
        routed_observations = sum(_int(count) for count in counts)
        shares = [_rate(_int(count), routed_observations) for count in counts]
        entropy = None
        if experts > 1 and routed_observations > 0:
            nonzero = [share for share in shares if share]
            entropy = float(-sum(share * np.log(share) for share in nonzero) / np.log(experts))
        low_use = [
            _rule(
                name="expert_routing_share", threshold=configured.low_routing_share, comparator="<",
                numerator=_int(count), denominator=routed_observations,
                sample_coverage=opportunities, minimum_coverage=configured.minimum_layer_observations,
            )
            for count in counts
        ]
        layers[str(layer_index)] = {
            "layer_index": layer_index,
            "layer_opportunities": opportunities,
            "expert_count": experts,
            "routed_observations": routed_observations,
            "routing_counts": [_int(count) for count in counts],
            "routing_shares": shares,
            "normalized_routing_entropy": entropy,
            "expert_routing_rules": low_use,
        }
    banks = {
        identifier: summarize_bank(accumulator, rules=configured)
        for identifier, accumulator in sorted(bank_accumulators.items())
    }
    return {
        "schema_version": 1,
        "rules": configured.to_dict(),
        "layers": layers,
        "banks": banks,
    }


def summarize_records(records: list[Any], *, rules: HealthRules | None = None) -> dict[str, Any]:
    """Merge batch records into run aggregates, then return a health report."""
    layer_opportunities: dict[int, int] = {}
    routers: dict[int, RouterDiagnostics] = {}
    banks: dict[str, BankAccumulator] = {}
    for record in records:
        for layer, count in record.layer_opportunities.items():
            layer_opportunities[layer] = layer_opportunities.get(layer, 0) + _int(count)
        for layer, diagnostic in record.router_diagnostics.items():
            routers[layer] = routers[layer].merge(diagnostic) if layer in routers else diagnostic
        for identifier, accumulator in record.bank_accumulators.items():
            banks[identifier] = banks[identifier].merge(accumulator) if identifier in banks else accumulator
    return summarize_run(layer_opportunities, routers, banks, rules=rules)

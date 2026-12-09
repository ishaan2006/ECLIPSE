"""Mathematical definitions and coverage behavior of the expert health report."""

from __future__ import annotations

import numpy as np
import pytest

from tools.ffn_observatory.aggregate import QuantizationSpec, reduce_bank_observation, reduce_router_diagnostics
from tools.ffn_observatory.health import HealthRules, summarize_bank, summarize_run


def _bank(values: list[float], *, opportunities: int | None = None, quantized: bool = False):
    quantization = QuantizationSpec(64.0, 0, 255) if quantized else None
    array = np.asarray(values, dtype=np.float64).reshape(1, 1, -1)
    result = reduce_bank_observation(
        array,
        np.ones(array.shape[:2], dtype=bool),
        bank_identifier="layer:0/routed:0",
        epsilon=0.0,
        quantization=quantization,
        stage_values={"masked": array.copy()} if quantized else None,
    )
    if opportunities is not None:
        result.bank_opportunities = opportunities
    return result


def test_routing_share_and_normalized_entropy_balanced_and_extreme_skew():
    balanced = reduce_router_diagnostics(np.array([0, 1, 2, 3]), 4)
    skewed = reduce_router_diagnostics(np.array([0] * 99 + [1]), 4)
    summary = summarize_run(
        {0: 100}, {0: balanced}, {}, rules=HealthRules(minimum_layer_observations=0)
    )
    layer = summary["layers"]["0"]
    assert layer["routing_shares"] == [0.25] * 4
    assert layer["normalized_routing_entropy"] == pytest.approx(1.0)

    layer = summarize_run({0: 100}, {0: skewed}, {})["layers"]["0"]
    assert layer["routing_shares"] == [0.99, 0.01, 0.0, 0.0]
    assert layer["normalized_routing_entropy"] == pytest.approx(
        -(0.99 * np.log(0.99) + 0.01 * np.log(0.01)) / np.log(4)
    )


def test_router_empty_and_single_expert_entropy_are_none():
    empty = reduce_router_diagnostics(np.array([], dtype=np.int64), 3)
    single = reduce_router_diagnostics(np.array([0, 0]), 1)
    result = summarize_run({0: 0, 1: 2}, {0: empty, 1: single}, {})
    assert result["layers"]["0"]["normalized_routing_entropy"] is None
    assert result["layers"]["1"]["normalized_routing_entropy"] is None
    assert result["layers"]["0"]["routing_shares"] == [None, None, None]


def test_unvisited_neurons_are_not_called_inactive_or_dead():
    report = summarize_bank(_bank([0.0, 0.0], opportunities=0))
    assert report["visited"] is False
    assert report["inactive_observed_neuron_indices"] == []
    assert [neuron["inactive_observed"] for neuron in report["neurons"]] == [False, False]
    assert [neuron["conditional_rate"] for neuron in report["neurons"]] == [None, None]


def test_inactive_observed_requires_positive_opportunities():
    report = summarize_bank(_bank([0.0, 2.0]))
    assert report["inactive_observed_neuron_indices"] == [0]
    assert report["neurons"][0]["conditional_rate"] == 0
    assert report["neurons"][1]["conditional_rate"] == 1


def test_zero_quantization_denominator_is_null_and_disabled_quantization_unavailable():
    quantized = summarize_bank(_bank([0.0, 0.0], quantized=True))
    assert quantized["quantization_loss"] == {"numerator": 0, "denominator": 0, "rate": None}
    assert quantized["rules"]["quantization_loss"]["status"] == "unknown_zero_denominator"
    disabled = summarize_bank(_bank([0.0, 1.0]))
    assert disabled["quantization_loss"] is None
    assert disabled["rules"]["quantization_loss"]["status"] == "unavailable"


def test_quantization_loss_rate_uses_masked_nonzero_denominator():
    values = np.array([[[0.0]], [[1.0]], [[0.0]], [[2.0]]])
    masked = np.array([[[0.001]], [[0.001]], [[0.001]], [[0.001]]])
    accumulator = reduce_bank_observation(
        values,
        np.ones((4, 1), dtype=bool),
        bank_identifier="layer:0/routed:0",
        epsilon=0.0,
        quantization=QuantizationSpec(64.0, 0, 255),
        stage_values={"masked": masked},
    )
    result = summarize_bank(accumulator)
    assert result["quantization_loss"] == {"numerator": 2, "denominator": 4, "rate": 0.5}


def test_saturation_denominator_uses_finite_eligible_observations():
    accumulator = reduce_bank_observation(
        np.array([[[1.0]], [[2.0]], [[3.0]]]),
        np.ones((3, 1), dtype=bool),
        bank_identifier="layer:0/routed:0",
        epsilon=0.0,
        quantization=QuantizationSpec(64.0, 0, 255),
        stage_values={"pre_clamp_codes": np.array([[[300.0]], [[1.0]], [[2.0]]])},
    )
    result = summarize_bank(accumulator)
    assert result["saturation"] == {"numerator": 1, "denominator": 3, "rate": pytest.approx(1 / 3)}


def test_thresholds_and_low_coverage_suppression_include_evidence():
    router = reduce_router_diagnostics(np.array([0] * 990 + [1] * 10), 2)
    high_coverage = summarize_run(
        {0: 1000}, {0: router}, {},
        rules=HealthRules(minimum_layer_observations=1000, low_routing_share=0.02),
    )["layers"]["0"]["expert_routing_rules"]
    assert high_coverage[0]["status"] == "ok"
    assert high_coverage[1] == {
        "rule": "expert_routing_share", "comparison": "<", "threshold": 0.02,
        "sample_coverage": 1000, "minimum_coverage": 1000, "numerator": 10,
        "denominator": 1000, "rate": 0.01, "status": "alert",
    }

    low_coverage = summarize_run(
        {0: 999}, {0: router}, {}, rules=HealthRules(minimum_layer_observations=1000)
    )["layers"]["0"]["expert_routing_rules"]
    assert all(item["status"] == "suppressed_low_coverage" for item in low_coverage)


def test_bank_thresholds_suppress_low_use_and_report_exact_counts():
    accumulator = _bank([0.0] * 100, opportunities=99)
    report = summarize_bank(
        accumulator,
        rules=HealthRules(minimum_bank_observations=100, saturation_rate=0.05),
    )
    assert report["rules"]["saturation"]["status"] == "unavailable"
    assert report["rules"]["saturation"]["sample_coverage"] == 99


def test_rules_reject_invalid_thresholds():
    with pytest.raises(ValueError, match="finite rate"):
        HealthRules(saturation_rate=1.1)

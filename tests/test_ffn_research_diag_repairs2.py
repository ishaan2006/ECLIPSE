"""Independent regressions for R79, R80 and R88 truth-pass repairs. [host]"""

from __future__ import annotations

import numpy as np
import pytest

from reference.stage3_calc_evaluator import evaluate_expression
from tools.ffn_observatory.research.clamp_tracker import track_int8_clamp_occupancy
from tools.ffn_observatory.research.evaluator_fuzzer import compare_candidate_with_oracle, run_fuzz_campaign
from tools.ffn_observatory.research.optimizer_compare import compare_optimizer_runs


def _optimizer(optimizer: str, replicate: int, **overrides):
    run = {
        "optimizer": optimizer,
        "implementation": "adamw-adapter-v1" if optimizer == "AdamW" else "muon-adapter-v1",
        "code_revision": "git:abc123",
        "hyperparameters": {"lr": 0.001, "weight_decay": 0.01},
        "parameter_groups": [{"name": "bias", "trainable": False}, {"name": "weight", "trainable": True}],
        "data_fingerprint": "data:1",
        "initialization_fingerprint": "init:1",
        "training_budget": {"steps": 2, "tokens": 4},
        "replicate": replicate,
        "loss_curve": [4.0, 2.0],
        "update_norms": [0.0, 0.5],
        "shifts": {"layer:0": 0},
        "quantization_diagnostics": {"saturated_codes": 0},
    }
    return {**run, **overrides}


def test_r79_reports_curves_norms_hyperparameters_and_code_revision_independently() -> None:
    runs = [_optimizer(name, seed) for name in ("AdamW", "Muon") for seed in (0, 1)]
    runs[0]["loss_curve"] = [5.0, 3.0]
    runs[0]["update_norms"] = [0.0, 0.25]
    report = compare_optimizer_runs(runs)

    assert report["may_claim_optimizer_superiority"] is True
    adamw_runs = next(row for row in report["comparisons"] if row["optimizer"] == "AdamW")["run_details"]
    assert adamw_runs[0]["loss_curve"] == [5.0, 3.0]
    assert adamw_runs[0]["update_norms"] == [0.0, 0.25]
    assert adamw_runs[0]["hyperparameters"] == {"lr": 0.001, "weight_decay": 0.01}
    assert adamw_runs[0]["code_revision"] == "git:abc123"
    assert adamw_runs[0]["update_norms"][0] == 0.0  # measured zero is retained
    pair = report["optimizer_pair_comparisons"][0]
    assert pair["mean_loss_curves"] == {"AdamW": [4.5, 2.5], "Muon": [4.0, 2.0]}
    assert pair["right_minus_left_loss_curve"] == [-0.5, -0.5]
    assert pair["right_minus_left_update_norm_curve"] == [0.0, 0.125]
    assert pair["configurations"]["AdamW"][0]["code_revision"] == "git:abc123"


@pytest.mark.parametrize(
    "changed,field",
    [({"data_fingerprint": "other"}, "data"), ({"training_budget": {"steps": 3, "tokens": 4}}, "budget")],
)
def test_r79_unmatched_data_or_budget_cannot_claim_superiority(changed, field) -> None:
    runs = [_optimizer(name, seed) for name in ("AdamW", "Muon") for seed in (0, 1)]
    runs[-1].update(changed)
    report = compare_optimizer_runs(runs)
    assert report["may_claim_optimizer_superiority"] is False
    assert report["unmatched_fields"] == [field]
    assert report["optimizer_pair_comparisons"][0]["right_minus_left_loss_curve"] is None


def test_r79_unreplicated_and_muon_without_adapter_are_rejected_for_claims() -> None:
    unreplicated = compare_optimizer_runs([_optimizer("AdamW", 0), _optimizer("Muon", 0)])
    assert unreplicated["may_claim_optimizer_superiority"] is False
    muon = _optimizer("Muon", 0, implementation=None)
    with pytest.raises(ValueError, match="explicit adapter"):
        compare_optimizer_runs([muon])


def test_r80_symmetric_and_asymmetric_endpoints_histograms_layers_and_shifts() -> None:
    codes = np.array([-128, -127, 0, 127], dtype=np.int8)
    symmetric = track_int8_clamp_occupancy(codes, endpoint_policy="symmetric")
    asymmetric = track_int8_clamp_occupancy(
        codes,
        endpoint_policy="asymmetric",
        layer_ids=np.array([0, 0, 1, 1]),
        shifts={0: 0, 1: 3},
    )

    assert symmetric["endpoint_policy"] == "symmetric"
    assert symmetric["endpoint_occupancy"] == {"minimum": 1, "maximum": 1}
    assert asymmetric["endpoint_occupancy"] == {"minimum": 1, "maximum": 1}
    assert asymmetric["code_histogram"]["0"] == 1
    assert asymmetric["code_histogram"]["-128"] == 1
    assert asymmetric["per_layer"]["0"]["shift"] == 0
    assert asymmetric["per_layer"]["1"]["shift"] == 3
    assert asymmetric["total_codes"] == 4


def test_r80_rounded_preclamp_code_and_update_induced_saturation_are_distinct() -> None:
    codes = np.array([127, 127, 0, -128], dtype=np.int8)
    report = track_int8_clamp_occupancy(
        codes,
        pre_clamp_values=np.array([127.4, 127.6, 0.0, -128.0]),
        previous_pre_clamp_values=np.array([127.4, 127.4, 0.0, -128.0]),
        endpoint_policy="asymmetric",
    )
    # nearest-even rounding yields 127, 128, 0, -128: only the second overflows.
    assert report["rounded_pre_clamp_codes"] == [127, 128, 0, -128]
    assert report["proven_pre_clamp_overflow_count"] == 1
    assert report["update_induced_saturation_count"] == 1
    assert report["saturation_trend"] == {"previous": 0, "current": 1, "delta": 1}


def test_r80_missing_preclamp_and_missing_shift_stay_null_not_zero() -> None:
    report = track_int8_clamp_occupancy(np.array([0], dtype=np.int8), layer_ids=np.array([4]), shifts={})
    assert report["proven_pre_clamp_overflow_count"] is None
    assert report["per_layer"]["4"]["shift"] is None
    assert report["code_histogram"]["0"] == 1


def test_r88_trailing_ascii_whitespace_uses_same_declared_grammar_and_depth_is_bounded() -> None:
    assert compare_candidate_with_oracle(evaluate_expression, "1 + 2 \t") is None
    report = run_fuzz_campaign(
        evaluate_expression,
        seed=24,
        max_cases=200,
        max_expression_depth=3,
        max_seconds=5.0,
    )
    assert report.counterexamples == ()
    assert report.maximum_generated_depth <= 3

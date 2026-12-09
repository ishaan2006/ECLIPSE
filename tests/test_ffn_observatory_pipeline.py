"""Recorded-only activation pipeline diagnostics."""

from tools.ffn_observatory.pipeline import (
    STAGE2_GATED_STAGES,
    STAGE3_SEQUENCE_EXPERT_STAGES,
    inspect_observation,
    inspect_pipeline,
)


def _record(**overrides):
    stages = {
        "up_proj": {"raw_value": 2.0, "dtype": "float32"},
        "relu_squared": {"raw_value": 4.0, "dtype": "float32"},
        "top_k_selected": {"raw_value": 1, "selected": True, "dtype": "bool"},
        "masked": {"raw_value": 4.0, "mask_decision": "kept"},
        "rounded_pre_clamp": {"raw_value": 4, "scale": 64, "dtype": "int16"},
        "clamped": {"raw_value": 4, "limits": [0, 255], "dtype": "uint8"},
        "decoded_input": {"raw_value": 4, "decoded_value": 4 / 64, "scale": 64},
    }
    stages.update(overrides)
    return stages


def _stage(report, name):
    return next(stage for stage in report["stages"] if stage["stage_id"] == name)


def test_selected_zero_is_distinct_from_masking():
    report = inspect_pipeline(_record(
        up_proj={"raw_value": 0.0}, relu_squared={"raw_value": 0.0},
        masked={"raw_value": 0.0, "mask_decision": "kept"},
        rounded_pre_clamp={"raw_value": 0}, clamped={"raw_value": 0, "limits": [0, 255]},
        decoded_input={"raw_value": 0, "decoded_value": 0.0},
    ))
    assert "zero_before_mask" in report["diagnostics"]
    assert "removed_by_mask" not in report["diagnostics"]
    assert _stage(report, "top_k_selected")["selected"] is True


def test_masked_positive_is_reported_as_removed_by_actual_mask():
    report = inspect_pipeline(_record(
        top_k_selected={"raw_value": 0, "selected": False},
        masked={"raw_value": 0.0, "mask_decision": "removed"},
    ))
    assert "removed_by_mask" in report["diagnostics"]
    assert _stage(report, "masked")["mask_decision"] == "removed"


def test_rounded_to_zero_requires_nonzero_masked_record():
    report = inspect_pipeline(_record(
        masked={"raw_value": 0.004, "mask_decision": "kept"},
        rounded_pre_clamp={"raw_value": 0, "scale": 64},
        clamped={"raw_value": 0, "limits": [0, 255]},
    ))
    assert "rounded_to_zero" in report["diagnostics"]


def test_exact_boundary_is_not_misclassified_as_clipped():
    report = inspect_pipeline(_record(
        rounded_pre_clamp={"raw_value": 255},
        clamped={"raw_value": 255, "limits": [0, 255]},
    ))
    assert "clipped" not in report["diagnostics"]


def test_out_of_range_rounded_code_is_clipped():
    report = inspect_pipeline(_record(
        rounded_pre_clamp={"raw_value": 256},
        clamped={"raw_value": 255, "limits": [0, 255]},
    ))
    assert "clipped" in report["diagnostics"]


def test_unrecorded_and_unsupported_stages_are_explicitly_unavailable():
    partial = inspect_pipeline({"up_proj": {"raw_value": 3.0}})
    assert _stage(partial, "relu_squared")["status"] == "unavailable"
    assert "not recorded" in _stage(partial, "relu_squared")["reason"]

    legacy = inspect_pipeline(
        {"up_proj": {"raw_value": 3.0}}, adapter_id="legacy_dense", bank_kind="dense",
        supported_stages=("up_proj", "relu_squared", "gated_product"),
    )
    assert _stage(legacy, "relu_squared")["status"] == "unavailable"
    assert "unsupported" in _stage(legacy, "relu_squared")["reason"]
    assert _stage(legacy, "gated_product")["status"] == "unavailable"


def test_values_are_recorded_verbatim_and_not_formula_reconstructed():
    traced = _record(up_proj={"raw_value": 2.0}, relu_squared={"raw_value": 99.0})
    report = inspect_pipeline(traced)
    assert _stage(report, "relu_squared")["raw_value"] == 99.0
    assert tuple(stage["stage_id"] for stage in report["stages"]) == STAGE3_SEQUENCE_EXPERT_STAGES


def test_nonfinite_stage_is_flagged_and_observation_selector_is_exact():
    observations = [{
        "observation_id": "sample:2/token:4", "bank_id": "layer:0/routed:1",
        "neuron_index": 7, "stages": _record(up_proj={"raw_value": float("nan")}),
    }]
    report = inspect_observation(
        observations, bank_id="layer:0/routed:1", neuron_index=7,
        observation_id="sample:2/token:4",
    )
    assert "nonfinite" in report["diagnostics"]
    assert _stage(report, "up_proj")["raw_value"] != _stage(report, "up_proj")["raw_value"]


def test_pipeline_stages_and_classifications():
    """Verify ordered pipeline stage layout and all diagnostic classifications."""
    # 1. zero_before_mask
    r_zero = inspect_pipeline(_record(
        up_proj={"raw_value": 0.0}, relu_squared={"raw_value": 0.0},
        top_k_selected={"raw_value": 1, "selected": True},
        masked={"raw_value": 0.0, "mask_decision": "kept"},
    ))
    assert tuple(s["stage_id"] for s in r_zero["stages"]) == STAGE3_SEQUENCE_EXPERT_STAGES
    assert "zero_before_mask" in r_zero["diagnostics"]
    assert "removed_by_mask" not in r_zero["diagnostics"]

    # 2. removed_by_mask
    r_mask = inspect_pipeline(_record(
        top_k_selected={"raw_value": 0, "selected": False},
        masked={"raw_value": 0.0, "mask_decision": "removed"},
    ))
    assert "removed_by_mask" in r_mask["diagnostics"]

    # 3. rounded_to_zero
    r_round = inspect_pipeline(_record(
        masked={"raw_value": 0.015, "mask_decision": "kept"},
        rounded_pre_clamp={"raw_value": 0, "scale": 64},
        clamped={"raw_value": 0, "limits": [0, 255]},
    ))
    assert "rounded_to_zero" in r_round["diagnostics"]

    # 4. clipped
    r_clip = inspect_pipeline(_record(
        rounded_pre_clamp={"raw_value": 260},
        clamped={"raw_value": 255, "limits": [0, 255]},
    ))
    assert "clipped" in r_clip["diagnostics"]

    # 5. exact boundary (not clipped)
    r_bound = inspect_pipeline(_record(
        rounded_pre_clamp={"raw_value": 255},
        clamped={"raw_value": 255, "limits": [0, 255]},
    ))
    assert "clipped" not in r_bound["diagnostics"]

    # 6. nonfinite
    r_nan = inspect_pipeline(_record(up_proj={"raw_value": float("inf")}))
    assert "nonfinite" in r_nan["diagnostics"]


def test_unsupported_stage_unavailable_reason():
    """Verify unsupported vs unrecorded stage unavailable reasons."""
    # Supported adapter with missing stage -> not recorded
    partial = inspect_pipeline({"up_proj": {"raw_value": 1.5}})
    unrec = _stage(partial, "relu_squared")
    assert unrec["status"] == "unavailable"
    assert "not recorded for this observation" in unrec["reason"]

    # Stage 2 gated does not expose relu_squared
    s2 = inspect_pipeline(
        {"gate_proj": {"raw_value": 1.0}, "up_proj": {"raw_value": 2.0}},
        adapter_id="stage2_gated",
        supported_stages=("gate_proj", "up_proj", "relu_squared", "gated_product"),
    )
    unsupp = _stage(s2, "relu_squared")
    assert unsupp["status"] == "unavailable"
    assert "is unsupported for adapter 'stage2_gated'" in unsupp["reason"]

    # Legacy adapter with unsupported stage
    legacy = inspect_pipeline(
        {"up_proj": {"raw_value": 3.0}}, adapter_id="legacy_dense", bank_kind="dense",
        supported_stages=("up_proj", "relu_squared"),
    )
    assert _stage(legacy, "relu_squared")["status"] == "unavailable"
    assert "is unsupported for adapter 'legacy_dense'" in _stage(legacy, "relu_squared")["reason"]


def test_signed_negative_gated_product_fixture_is_valid():
    """Stage 2 gated products can be signed negative and are valid, not clipped or nonfinite."""
    s2_record = {
        "gate_proj": {"raw_value": -1.25, "dtype": "float32"},
        "up_proj": {"raw_value": 2.5, "dtype": "float32"},
        "gated_product": {"raw_value": -3.125, "decoded_value": -3.125, "dtype": "float32"},
    }
    report = inspect_pipeline(s2_record, adapter_id="stage2_gated")
    assert report["adapter_id"] == "stage2_gated"
    assert tuple(s["stage_id"] for s in report["stages"]) == STAGE2_GATED_STAGES
    assert report["diagnostics"] == []  # negative product is valid, not clipped or nonfinite
    gated = _stage(report, "gated_product")
    assert gated["status"] == "available"
    assert gated["raw_value"] == -3.125
    assert gated["decoded_value"] == -3.125
    assert "relu_squared" not in [s["stage_id"] for s in report["stages"]]

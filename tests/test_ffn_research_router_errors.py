"""R22 synthetic joins: expected group means are hand-computed from the fixture."""

import pytest

from tools.ffn_observatory.research.router_on_errors import (
    join_router_errors,
    stage3_router_capability,
)


def test_joins_by_run_sample_target_and_stage_then_stratifies_errors() -> None:
    positions = [
        {"run_id": "a", "sample_id": "s", "input_position": 0, "target_position": 1,
         "decode_mode": "raw", "origin": "model", "correct": True, "position_class": "digit",
         "digit_indices": (0,)},
        {"run_id": "a", "sample_id": "s", "input_position": 1, "target_position": 2,
         "decode_mode": "raw", "origin": "model", "correct": False, "position_class": "digit",
         "digit_indices": (1,)},
        # Same sample and target, but a different stage; must not be mistaken for the wrong raw row.
        {"run_id": "a", "sample_id": "s", "input_position": 1, "target_position": 2,
         "decode_mode": "constrained", "origin": "model", "correct": True, "position_class": "digit",
         "digit_indices": (1,)},
        {"run_id": "a", "sample_id": "pad", "input_position": 7, "target_position": 8,
         "decode_mode": "raw", "origin": "model", "correct": True, "position_class": "digit",
         "digit_indices": (0,)},
        {"run_id": "a", "sample_id": "runtime", "input_position": 0, "target_position": 1,
         "decode_mode": "raw", "origin": "runtime", "correct": None, "position_class": "digit",
         "digit_indices": (0,)},
    ]
    routers = [
        {"run_id": "a", "sample_id": "s", "position": 1, "stage": "raw", "layer": 3,
         "chosen_expert": 0, "margin": 2.0, "entropy": 0.5},
        {"run_id": "a", "sample_id": "s", "position": 2, "stage": "raw", "layer": 3,
         "chosen_expert": 1, "margin": 4.0, "entropy": 1.5},
        {"run_id": "a", "sample_id": "s", "position": 2, "stage": "constrained", "layer": 4,
         "chosen_expert": 1, "margin": 0.0, "entropy": 0.0},
        # Padding and runtime records are present in router telemetry but are not eligible labels.
        {"run_id": "a", "sample_id": "pad", "position": 8, "stage": "raw", "layer": 3,
         "chosen_expert": 7, "margin": 9.0, "entropy": 0.1},
        {"run_id": "a", "sample_id": "runtime", "position": 1, "stage": "raw", "layer": 3,
         "chosen_expert": 7, "margin": 9.0, "entropy": 0.1},
        {"run_id": "other-run", "sample_id": "s", "position": 1, "stage": "raw", "layer": 3,
         "chosen_expert": 7, "margin": 9.0, "entropy": 0.1},
    ]
    report = join_router_errors(positions=positions, routers=routers,
        capability=stage3_router_capability(available=True))

    assert report["matched_count"] == 5
    assert report["unmatched_position_count"] == 0
    assert report["unmatched_router_count"] == 1
    assert report["excluded"] == {"runtime_origin": 1}
    raw_rows = {row["outcome"]: row for row in report["strata"] if row["stage"] == "raw"}
    assert raw_rows["right"]["count"] == 2
    assert raw_rows["right"]["expert_counts"] == {0: 1, 7: 1}
    assert raw_rows["right"]["mean_margin"] == 5.5
    assert raw_rows["wrong"]["digit_position"] == 1
    assert raw_rows["wrong"]["mean_entropy"] == 1.5
    assert "do not imply causation" in report["interpretation"]


def test_missing_router_observation_and_null_metric_are_not_zero() -> None:
    position = {"run_id": "r", "sample_id": "x", "target_position": 0, "decode_mode": "m",
                "correct": False, "origin": "model"}
    report = join_router_errors(positions=[position], routers=[{
        "run_id": "elsewhere", "sample_id": "x", "position": 0, "stage": "m", "layer": 0,
        "chosen_expert": 0, "margin": None, "entropy": None,
    }], capability=stage3_router_capability(available=True))
    assert report["unmatched_position_count"] == 1
    assert report["excluded"] == {"missing_router_observation": 1}
    assert report["strata"] == []

    matched = join_router_errors(positions=[position], routers=[{
        "run_id": "r", "sample_id": "x", "position": 0, "stage": "m", "layer": 0,
        "chosen_expert": 0, "margin": 0, "entropy": 0,
    }], capability=stage3_router_capability(available=True))
    assert matched["strata"][0]["mean_margin"] == 0.0
    assert matched["strata"][0]["margin_count"] == 1
    assert matched["strata"][0]["mean_entropy"] == 0.0


def test_stage3_without_capture_reports_unsupported_not_zero_router_counts() -> None:
    capability = stage3_router_capability(available=False, reason="selected expert indices were not captured")
    report = join_router_errors(positions=[{}], routers=[], capability=capability)
    assert report["status"] == "unsupported"
    assert report["matched_count"] == 0
    assert report["reason"] == "selected expert indices were not captured"


def test_conflicting_or_malformed_join_data_is_rejected() -> None:
    capability = stage3_router_capability(available=True)
    bad_bool_position = {"run_id": "r", "sample_id": "s", "target_position": True, "decode_mode": "m"}
    with pytest.raises(ValueError, match="non-negative integer"):
        join_router_errors(positions=[bad_bool_position], routers=[], capability=capability)

    router = {"run_id": "r", "sample_id": "s", "position": 1, "stage": "m", "layer": 0,
              "chosen_expert": 0, "margin": -0.1, "entropy": 0.0}
    with pytest.raises(ValueError, match="margin must be non-negative"):
        join_router_errors(positions=[], routers=[router], capability=capability)

    duplicate = {"run_id": "r", "sample_id": "s", "position": 1, "stage": "m", "layer": 0,
                 "chosen_expert": 0, "margin": 0, "entropy": 0}
    with pytest.raises(ValueError, match="duplicate router identity"):
        join_router_errors(positions=[], routers=[duplicate, duplicate], capability=capability)

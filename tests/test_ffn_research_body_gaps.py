"""Behavioural acceptance tests for spec-body gaps in R02, R57, and R39.

Gap requirements from truth pass (2026-11-13):
- R02: audited manual overrides kept apart from machine labels (override record
  with author/reason/time, machine label preserved).
- R57: separate S and C fields and real parser_state (not hardcoded).
- R39: quantised-representation endpoint check, requantisation effects measurement,
  shared-lineage validation, non-constant grid test.

Includes:
- Adversarial / negative cases for each feature
- Null-versus-zero cases (missing/undefined vs real 0)
- Independently hand-computed expected values
"""

from __future__ import annotations

import pytest
import torch

from tools.ffn_observatory.research import soup
from tools.ffn_observatory.research.allowed_set_stepper import inspect_step
from tools.ffn_observatory.research.classify import (
    PRIMARY_COPY_ONLY,
    PRIMARY_NONE,
    PRIMARY_OPERATOR_DIRECTION,
    PRIMARY_SYNTAX,
    PRIMARY_UNKNOWN,
    PRIMARY_UNSCORED,
    ManualOverride,
    classify_expression_pair,
)

# ======================================================================================================================
# R02: Audited Manual Overrides
# ======================================================================================================================


def test_r02_manual_override_preserves_machine_classification_and_records_audit() -> None:
    # Machine classifies "12 - 4" vs "4 - 12" as operator_direction (direction reversal).
    machine = classify_expression_pair(gold="12 - 4", produced="4 - 12")
    assert machine.primary == PRIMARY_OPERATOR_DIRECTION
    assert "direction_reversal" in machine.labels
    assert machine.override is None

    # An auditor reviews and overrides the classification with an audit record
    override = ManualOverride(
        author="evaluator-curator-42",
        reason="Intentional prompt symmetry test item; treat as pedagogical variant",
        time="2026-11-13T12:00:00Z",
        primary=PRIMARY_UNKNOWN,
        labels=("pedagogical_variant",),
    )

    overridden = machine.with_override(override)

    # Machine classification MUST be preserved un-overwritten
    assert overridden.machine_primary == machine.primary
    assert overridden.machine_labels == machine.labels
    assert "direction_reversal" in overridden.machine_labels

    # Effective classification reflects the audited override
    assert overridden.primary == PRIMARY_UNKNOWN
    assert overridden.labels == ("pedagogical_variant",)
    assert overridden.override == override
    assert overridden.override.author == "evaluator-curator-42"
    assert overridden.override.reason == "Intentional prompt symmetry test item; treat as pedagogical variant"
    assert overridden.override.time == "2026-11-13T12:00:00Z"
    assert overridden.override.timestamp == "2026-11-13T12:00:00Z"
    assert overridden.has_override is True


def test_r02_null_versus_zero_and_unscored() -> None:
    # Null gold: unparseable / missing -> unscored
    null_gold = classify_expression_pair(gold=None, produced="0")
    assert null_gold.primary == PRIMARY_UNSCORED
    assert null_gold.gold_scored is False
    assert null_gold.gold_value is None
    assert null_gold.machine_primary == PRIMARY_UNSCORED

    # Real zero gold: "0" vs "0" -> numerically equal, primary "none"
    real_zero = classify_expression_pair(gold="0", produced="0")
    assert real_zero.primary == PRIMARY_NONE
    assert real_zero.gold_scored is True
    assert real_zero.gold_value == 0
    assert real_zero.produced_value == 0
    assert real_zero.numerically_equal is True
    assert real_zero.machine_primary == PRIMARY_NONE

    # Real zero gold: "0" vs "1" -> literal change, primary "copy_only"
    zero_diff = classify_expression_pair(gold="0", produced="1")
    assert zero_diff.primary == PRIMARY_COPY_ONLY
    assert zero_diff.gold_scored is True
    assert zero_diff.gold_value == 0
    assert zero_diff.produced_value == 1
    assert zero_diff.numerically_equal is False


def test_r02_adversarial_override_validation() -> None:
    # Empty author rejected
    with pytest.raises(ValueError, match="author"):
        ManualOverride(author="", reason="valid", time="2026-11-13", primary=PRIMARY_SYNTAX)

    # Empty reason rejected
    with pytest.raises(ValueError, match="reason"):
        ManualOverride(author="auditor", reason="  ", time="2026-11-13", primary=PRIMARY_SYNTAX)

    # Empty time rejected
    with pytest.raises(ValueError, match="time"):
        ManualOverride(author="auditor", reason="valid", time="", primary=PRIMARY_SYNTAX)

    # Invalid primary category rejected
    with pytest.raises(ValueError, match="primary category"):
        ManualOverride(author="auditor", reason="valid", time="2026-11-13", primary="nonexistent_class")


# ======================================================================================================================
# R57: Separate S and C fields and real parser_state
# ======================================================================================================================


def test_r57_stepper_exposes_separate_s_and_c_and_union() -> None:
    pieces = {0: "5", 1: "9", 2: "+"}
    step = inspect_step(
        prompt="buy 351 apples and 905 oranges",
        constants=("10", "60"),
        state=("90",),
        pieces=pieces,
        raw_scores=(1.0, 4.0, 3.0),
        position=8,
        row_id="synthetic-1",
    )
    # S and C must exist as separate explicit fields
    assert step["S"] == ["351", "905"]
    assert step["C"] == ["10", "60"]
    # Union must be prompt numbers | constants
    assert step["allowed_numbers_union"] == ["10", "351", "60", "905"]
    assert step["union"] == ["10", "351", "60", "905"]
    # Backward compatible fields must also exist
    assert step["prompt_numbers_S"] == ["351", "905"]
    assert step["constants_C"] == ["10", "60"]


def test_r57_parser_state_not_hardcoded_and_tracks_state() -> None:
    pieces = {0: "5", 1: "9", 2: "+", 3: "</calc>"}
    
    # 1. State with active numeric prefix "90" is in_number
    step_num = inspect_step(
        prompt="351 and 905",
        constants=(),
        state=("90",),
        pieces=pieces,
        raw_scores=(1.0, 4.0, 3.0, 0.0),
        position=5,
    )
    assert step_num["parser_state"] == "in_number"

    # 2. State at start (prefix "", position 0) is at_start
    step_start = inspect_step(
        prompt="351 and 905",
        constants=(),
        state=("",),
        pieces=pieces,
        raw_scores=(1.0, 4.0, 3.0, 0.0),
        position=0,
    )
    assert step_start["parser_state"] == "at_start"

    # 3. Caller-specified explicit parser_state must be preserved (not overridden to 'inside_calc')
    step_explicit = inspect_step(
        prompt="351 and 905",
        constants=(),
        state=("",),
        pieces=pieces,
        raw_scores=(1.0, 4.0, 3.0, 0.0),
        position=6,
        parser_state="after_operator",
    )
    assert step_explicit["parser_state"] == "after_operator"

    # 4. State tuple carrying parser state directly: state=("", "after_close_bracket")
    step_tuple = inspect_step(
        prompt="351 and 905",
        constants=(),
        state=("", "after_close_bracket"),
        pieces=pieces,
        raw_scores=(1.0, 4.0, 3.0, 0.0),
        position=7,
    )
    assert step_tuple["parser_state"] == "after_close_bracket"


def test_r57_null_versus_zero_position_and_empty_prompt() -> None:
    pieces = {0: "0", 1: "1"}
    # Prompt with real 0 vs prompt with no numbers (empty S)
    step_zero = inspect_step(
        prompt="result is 0",
        constants=(),
        state=("",),
        pieces=pieces,
        raw_scores=(1.0, 0.0),
        position=0,
    )
    assert step_zero["S"] == ["0"]
    assert step_zero["position"] == 0

    step_empty = inspect_step(
        prompt="no numbers here",
        constants=(),
        state=("",),
        pieces=pieces,
        raw_scores=(1.0, 0.0),
        position=None,
    )
    assert step_empty["S"] == []
    assert step_empty["position"] is None


# ======================================================================================================================
# R39: Shared-lineage, Quantized Endpoints, Requantization Effects, Non-Constant Grid
# ======================================================================================================================


def _toy_model_state(seed: int = 1) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    return {
        "weight": torch.randn(4, 4, dtype=torch.float32),
        "bias": torch.randn(4, dtype=torch.float32),
        "buffer": torch.tensor([1, 2, 3], dtype=torch.int64),
    }


def test_r39_shared_lineage_validation() -> None:
    m1 = _toy_model_state(1)
    m2 = _toy_model_state(2)
    buffers = {"buffer"}

    # Matching lineages succeed
    res = soup.soup_checkpoints(
        [m1, m2], [1.0, 1.0], buffer_keys=buffers,
        lineages=["lineage-trunk-v1", "lineage-trunk-v1"],
    )
    assert res.lineage == "lineage-trunk-v1"

    # Mismatched lineages raise LineageMismatchError
    with pytest.raises(soup.LineageMismatchError, match="lineage"):
        soup.soup_checkpoints(
            [m1, m2], [1.0, 1.0], buffer_keys=buffers,
            lineages=["lineage-trunk-v1", "lineage-branch-different"],
        )

    # Embedded lineage mismatch in state dict
    m1_tag = dict(m1)
    m2_tag = dict(m2)
    m1_tag["__lineage__"] = "trunk-A"
    m2_tag["__lineage__"] = "trunk-B"
    with pytest.raises(soup.LineageMismatchError, match="lineage"):
        soup.soup_checkpoints([m1_tag, m2_tag], [1.0, 1.0], buffer_keys=buffers)


def test_r39_quantized_endpoint_verification() -> None:
    # Create two checkpoints with integer-quantized weights under scale 0.1
    scale = 0.1
    m1 = {
        "weight": torch.round(torch.randn(4, 4) * 5) * scale,
        "buffer": torch.tensor([10, 20]),
    }
    m2 = {
        "weight": torch.round(torch.randn(4, 4) * 5) * scale,
        "buffer": torch.tensor([10, 20]),
    }
    buffers = {"buffer"}
    spec = {"scale": scale, "code_minimum": -128, "code_maximum": 127, "representation": "int8"}

    # Endpoint check passes when sources reproduce bit-exactly under declared representation
    check = soup.verify_quantized_endpoints(
        m1, m2, buffer_keys=buffers, quantization_spec=spec,
    )
    assert check["endpoint_0_reproduced"] is True
    assert check["endpoint_1_reproduced"] is True


def test_r39_requantization_effects_measurement() -> None:
    # Hand-computed continuous float values: [0.12, -0.24, 0.36]
    # Requantized with scale 0.1 -> codes [1, -2, 4], dequantized [0.1, -0.2, 0.4]
    # Errors: [0.02, -0.04, -0.04]
    # Squared errors: [0.0004, 0.0016, 0.0016] -> mean = 0.0036 / 3 = 0.0012
    # Hand-computed MSE = 0.0012, Max error = 0.04
    t = torch.tensor([0.12, -0.24, 0.36], dtype=torch.float32)
    state = {"weight": t}
    spec = {"scale": 0.1, "code_minimum": -128, "code_maximum": 127, "representation": "int8"}

    effects = soup.measure_requantization_effects(state, buffer_keys=set(), quantization_spec=spec)
    
    assert abs(effects["overall_mse"] - 0.0012) < 1e-6
    assert abs(effects["overall_max_error"] - 0.04) < 1e-6
    assert effects["overall_snr_db"] > 0
    assert "weight" in effects["per_tensor"]
    assert abs(effects["per_tensor"]["weight"]["mse"] - 0.0012) < 1e-6


def test_r39_non_constant_interpolation_grid() -> None:
    m1 = _toy_model_state(10)
    m2 = _toy_model_state(20)
    buffers = {"buffer"}

    # Analytic non-constant accuracy: quadratic curve peaking at midpoint
    # acc(t) = 0.8 - 4 * (t - 0.5)^2 * 0.3 -> t=0: 0.5, t=0.5: 0.8, t=1: 0.5
    def analytic_accuracy(state: dict[str, torch.Tensor]) -> float:
        # Compute t from projection between m1 and m2 weights
        w = state["weight"]
        diff = m2["weight"] - m1["weight"]
        t = float(torch.sum((w - m1["weight"]) * diff) / torch.sum(diff * diff))
        return round(0.8 - 4.0 * ((t - 0.5) ** 2) * 0.3, 4)

    spec = {"scale": 0.05, "code_minimum": -128, "code_maximum": 127, "representation": "int8"}
    records = soup.evaluate_interpolation_grid(
        m1, m2,
        coefficients=[0.0, 0.25, 0.5, 0.75, 1.0],
        buffer_keys=buffers,
        selection_accuracy_function=analytic_accuracy,
        quantization_spec=spec,
    )

    accuracies = [r["selection_accuracy"] for r in records]
    # Check that grid accuracies are strictly NON-CONSTANT
    assert len(set(accuracies)) > 1
    assert accuracies[0] == 0.5
    assert accuracies[2] == 0.8
    assert accuracies[4] == 0.5

    # Check that quantization effects are measured at each interpolation step
    for record in records:
        assert "quantization_effects" in record
        assert record["quantization_effects"]["overall_mse"] >= 0.0

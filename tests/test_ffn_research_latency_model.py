"""Tests for R114 reply latency model.

Verifies:
- Hand-computed heterogeneous step costs and overhead reconciliation [host]
- All-measured [CEmu-standin-rom] vs estimated [ESTIMATE] label propagation
- Null-versus-zero test: missing/unknown (None) vs real finite 0 cycles
- Unknown component handling and lower bound calculation
- Startup not omitted gate requirement
- Host wall time not mistaken for target cycle time gate requirement
- Reconciliation against observed CEmu totals (including adversarial total < parts)
- Adversarial inputs: negative cycles, bools, forbidden [device] labels, duplicate step IDs
- Slot-token rewrite preview integration (R70)
- CLI invocation and error exit codes
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.ffn_observatory.research.latency_model import (
    DEFAULT_TARGET_CLOCK_HZ,
    LABEL_ESTIMATE,
    LABEL_MEASURED,
    OverheadCost,
    ReplyLatencyModel,
    StepCost,
    apply_slot_token_rewrite,
    main,
    parse_latency_model_input,
)

# ==============================================================================
# 1. Hand-Calculated Reconciliation with Heterogeneous Steps
# ==============================================================================


def test_hand_calculated_reconciliation_heterogeneous_steps() -> None:
    """Verify exact heterogeneous step costs, startup overhead, and latency conversion."""
    # Independent analytic reference values:
    # Overheads:
    #   setup: 120_000 cycles [CEmu-standin-rom]
    #   evaluator: 40_000 cycles [ESTIMATE]
    #   transfer: 15_000 cycles [CEmu-standin-rom]
    #   termination: 5_000 cycles [CEmu-standin-rom]
    #   overhead_sum = 120_000 + 40_000 + 15_000 + 5_000 = 180_000 cycles
    #
    # Steps:
    #   step_0: base=1_200_000, constrained=10_000, fallback=0, slot=0, extra=0 => 1_210_000 cycles
    #   step_1: base=1_150_000, constrained=25_000, fallback=65_000, slot=1_500, extra=500 => 1_242_000 cycles
    #   step_2: base=1_300_000, constrained=0, fallback=0, slot=0, extra=0 => 1_300_000 cycles
    #   step_sum = 1_210_000 + 1_242_000 + 1_300_000 = 3_752_000 cycles
    #
    # Total cycles = 180_000 + 3_752_000 = 3_932_000 cycles
    # Target clock = 48,000,000 Hz
    # Target latency = 3_932_000 / 48_000_000 = 0.08191666666666667 seconds = 81.91666666666667 ms
    expected_overhead = 180_000
    expected_step_sum = 3_752_000
    expected_total_cycles = expected_overhead + expected_step_sum
    expected_latency_seconds = expected_total_cycles / 48_000_000.0
    expected_latency_ms = expected_latency_seconds * 1000.0

    setup = OverheadCost("setup", 120_000, LABEL_MEASURED, "Model mapping and context setup")
    evaluator = OverheadCost("evaluator", 40_000, LABEL_ESTIMATE, "Expression evaluator")
    transfer = OverheadCost("transfer", 15_000, LABEL_MEASURED, "VRAM and result transfer")
    termination = OverheadCost("termination", 5_000, LABEL_MEASURED, "OS return")

    steps = [
        StepCost(
            step_id="step_0",
            base_token_cycles=1_200_000,
            base_token_label=LABEL_MEASURED,
            constrained_cycles=10_000,
            constrained_label=LABEL_ESTIMATE,
            fallback_cycles=0,
            slot_token_cycles=0,
            extra_step_cycles=0,
        ),
        StepCost(
            step_id="step_1",
            base_token_cycles=1_150_000,
            base_token_label=LABEL_MEASURED,
            constrained_cycles=25_000,
            constrained_label=LABEL_ESTIMATE,
            fallback_cycles=65_000,
            slot_token_cycles=1_500,
            extra_step_cycles=500,
        ),
        StepCost(
            step_id="step_2",
            base_token_cycles=1_300_000,
            base_token_label=LABEL_MEASURED,
            constrained_cycles=0,
            fallback_cycles=0,
            slot_token_cycles=0,
            extra_step_cycles=0,
        ),
    ]

    model = ReplyLatencyModel(
        setup=setup,
        evaluator=evaluator,
        transfer=transfer,
        termination=termination,
        steps=steps,
        target_clock_hz=DEFAULT_TARGET_CLOCK_HZ,
    )

    report = model.evaluate()

    assert report["total_cycles"] == expected_total_cycles
    assert report["summary"]["total_overhead_cycles"] == expected_overhead
    assert report["summary"]["total_step_cycles"] == expected_step_sum
    assert report["total_latency_seconds"] == pytest.approx(expected_latency_seconds)
    assert report["total_latency_ms"] == pytest.approx(expected_latency_ms)
    assert report["status"] == "reconciled"
    assert report["reconciliation"]["reconciled"] is True
    assert report["reconciliation"]["unattributed_overhead_cycles"] == 0
    # Mixed measured and estimated components must report [ESTIMATE]
    assert report["result_label"] == LABEL_ESTIMATE


# ==============================================================================
# 2. Pure Measured [CEmu-standin-rom] Label Propagation
# ==============================================================================


def test_pure_measured_cemu_components_yield_measured_label() -> None:
    """When all overheads and step costs are measured in CEmu, label is [CEmu-standin-rom]."""
    setup = OverheadCost("setup", 100_000, LABEL_MEASURED)
    evaluator = OverheadCost("evaluator", 0, LABEL_MEASURED)
    transfer = OverheadCost("transfer", 10_000, LABEL_MEASURED)
    termination = OverheadCost("termination", 5_000, LABEL_MEASURED)

    step = StepCost(
        step_id="step_0",
        base_token_cycles=1_000_000,
        base_token_label=LABEL_MEASURED,
        constrained_cycles=0,
        constrained_label=LABEL_MEASURED,
        fallback_cycles=0,
        fallback_label=LABEL_MEASURED,
        slot_token_cycles=0,
        slot_token_label=LABEL_MEASURED,
        extra_step_cycles=0,
        extra_step_label=LABEL_MEASURED,
    )

    model = ReplyLatencyModel(setup, evaluator, transfer, termination, [step])
    report = model.evaluate()

    assert report["result_label"] == LABEL_MEASURED
    assert "device" not in report["result_label"].lower()
    assert report["total_cycles"] == 1_115_000
    assert report["status"] == "reconciled"


# ==============================================================================
# 3. Null-versus-Zero and Unknown Propagation
# ==============================================================================


def test_null_versus_zero_and_unknown_handling() -> None:
    """Distinguish real finite zero cycles (defined) from missing/unknown None (causes unknown total)."""
    # Case A: Real zero cycles (e.g. 0 fallback cycles because no fallback occurred)
    setup_zero = OverheadCost("setup", 50_000)
    evaluator_zero = OverheadCost("evaluator", 0)  # real 0
    transfer_zero = OverheadCost("transfer", 10_000)
    termination_zero = OverheadCost("termination", 5_000)

    step_zero = StepCost(
        step_id="step_0",
        base_token_cycles=500_000,
        constrained_cycles=0,  # real 0
        fallback_cycles=0,     # real 0
        slot_token_cycles=0,   # real 0
        extra_step_cycles=0,   # real 0
    )

    model_zero = ReplyLatencyModel(setup_zero, evaluator_zero, transfer_zero, termination_zero, [step_zero])
    report_zero = model_zero.evaluate()

    assert report_zero["total_cycles"] == 565_000
    assert report_zero["status"] == "reconciled"
    assert report_zero["reconciliation"]["has_missing_components"] is False
    assert len(report_zero["reconciliation"]["unknown_components"]) == 0

    # Case B: Unknown/None cycles (e.g. unmeasured evaluator overhead)
    evaluator_unknown = OverheadCost("evaluator", None)  # unknown
    model_unknown = ReplyLatencyModel(setup_zero, evaluator_unknown, transfer_zero, termination_zero, [step_zero])
    report_unknown = model_unknown.evaluate()

    assert report_unknown["total_cycles"] is None
    assert report_unknown["total_latency_seconds"] is None
    assert report_unknown["total_latency_ms"] is None
    assert report_unknown["status"] == "unknown"
    assert report_unknown["reconciliation"]["has_missing_components"] is True
    assert "overhead.evaluator" in report_unknown["reconciliation"]["unknown_components"]
    assert report_unknown["reconciliation"]["reconciled"] is False


# ==============================================================================
# 4. Lower Bound Calculation with Missing Components
# ==============================================================================


def test_lower_bound_summing_known_components() -> None:
    """When allow_lower_bound=True, unknown components are treated as 0 for lower bound."""
    setup = OverheadCost("setup", 100_000, LABEL_MEASURED)
    evaluator = OverheadCost("evaluator", None)  # Unknown
    transfer = OverheadCost("transfer", 15_000, LABEL_MEASURED)
    termination = OverheadCost("termination", 5_000, LABEL_MEASURED)

    step_0 = StepCost(
        step_id="s0",
        base_token_cycles=1_000_000,
        base_token_label=LABEL_MEASURED,
        fallback_cycles=None,  # Unknown
    )

    # Independent hand-computed lower bound:
    # Known overhead: 100_000 + 15_000 + 5_000 = 120_000
    # Known step_0: 1_000_000
    # Lower bound total = 1_120_000
    expected_lower_bound = 1_120_000

    # Without lower bound flag -> unknown
    model_strict = ReplyLatencyModel(setup, evaluator, transfer, termination, [step_0], allow_lower_bound=False)
    report_strict = model_strict.evaluate()
    assert report_strict["total_cycles"] is None
    assert report_strict["status"] == "unknown"

    # With lower bound flag -> lower bound total
    model_lb = ReplyLatencyModel(setup, evaluator, transfer, termination, [step_0], allow_lower_bound=True)
    report_lb = model_lb.evaluate()
    assert report_lb["total_cycles"] == expected_lower_bound
    assert report_lb["status"] == "lower_bound"
    assert report_lb["is_lower_bound"] is True
    assert "lower bound" in report_lb["result_label"]
    assert report_lb["reconciliation"]["has_missing_components"] is True
    assert set(report_lb["reconciliation"]["unknown_components"]) == {"overhead.evaluator", "step[s0].fallback"}


# ==============================================================================
# 5. Gate Requirement: Startup Not Omitted
# ==============================================================================


def test_startup_must_not_be_omitted() -> None:
    """Gate requirement: startup (setup) is not omitted."""
    # When setup is omitted in payload, parse_latency_model_input flags setup as unknown
    payload = {
        # 'setup' omitted!
        "evaluator": {"cycles": 1000},
        "transfer": {"cycles": 2000},
        "termination": {"cycles": 3000},
        "steps": [{"step_id": "s0", "base_token_cycles": 500_000}],
    }
    model = parse_latency_model_input(payload)
    report = model.evaluate()

    # Omitted startup must NOT default to 0; it must be flagged as missing
    assert report["total_cycles"] is None
    assert "overhead.setup" in report["reconciliation"]["unknown_components"]
    assert report["status"] == "unknown"

    # Passing non-OverheadCost directly to ReplyLatencyModel raises TypeError
    with pytest.raises(TypeError, match="setup must be an OverheadCost instance"):
        ReplyLatencyModel(
            setup=None,  # type: ignore[arg-type]
            evaluator=OverheadCost("evaluator", 0),
            transfer=OverheadCost("transfer", 0),
            termination=OverheadCost("termination", 0),
            steps=[],
        )


# ==============================================================================
# 6. Gate Requirement: Host Wall Time Not Mistaken for Target Cycles
# ==============================================================================


def test_host_wall_time_not_mistaken_for_target_cycle_time() -> None:
    """Gate requirement: host wall time is not mistaken for target cycle time."""
    # Host measured duration: 15 ms (0.015 s)
    # Target CPU cycles: 48_000_000 cycles (at 48 MHz = 1.0 s target latency)
    setup = OverheadCost("setup", 48_000_000)
    model = ReplyLatencyModel(
        setup=setup,
        evaluator=OverheadCost("evaluator", 0),
        transfer=OverheadCost("transfer", 0),
        termination=OverheadCost("termination", 0),
        steps=[],
        target_clock_hz=48_000_000,
        host_wall_time_seconds=0.015,
    )
    report = model.evaluate()

    assert report["total_cycles"] == 48_000_000
    # Target latency is 1.0 second (1000 ms), completely decoupled from the 15 ms host runner time
    assert report["total_latency_seconds"] == 1.0
    assert report["total_latency_ms"] == 1000.0
    assert report["host_wall_time_seconds"] == 0.015
    assert "host-side profiler/runner overhead" in report["host_wall_time_disclaimer"]


# ==============================================================================
# 7. Cross-Reconciliation with Observed CEmu Timing
# ==============================================================================


def test_cross_reconciliation_against_observed_cemu_cycles() -> None:
    """Verify reconciliation and unattributed overhead against observed full-run CEmu cycles."""
    setup = OverheadCost("setup", 200_000, LABEL_MEASURED)
    evaluator = OverheadCost("evaluator", 50_000, LABEL_MEASURED)
    transfer = OverheadCost("transfer", 20_000, LABEL_MEASURED)
    termination = OverheadCost("termination", 10_000, LABEL_MEASURED)
    step = StepCost("step_0", base_token_cycles=2_000_000, base_token_label=LABEL_MEASURED)

    # Sum of parts = 280_000 + 2_000_000 = 2_280_000
    # Observed total = 2_500_000
    # Unattributed overhead = 2_500_000 - 2_280_000 = 220_000
    # Overhead ratio = 220_000 / 2_500_000 = 0.088 (8.8%)
    model_reconciled = ReplyLatencyModel(
        setup, evaluator, transfer, termination, [step],
        observed_total_cycles=2_500_000,
    )
    report_rec = model_reconciled.evaluate()
    assert report_rec["reconciliation"]["reconciled"] is True
    assert report_rec["reconciliation"]["unattributed_overhead_cycles"] == 220_000
    assert report_rec["reconciliation"]["overhead_ratio"] == pytest.approx(0.088)

    # Adversarial case: observed total is LESS than sum of parts (2_000_000 < 2_280_000)
    model_inconsistent = ReplyLatencyModel(
        setup, evaluator, transfer, termination, [step],
        observed_total_cycles=2_000_000,
    )
    report_inconsistent = model_inconsistent.evaluate()
    assert report_inconsistent["reconciliation"]["reconciled"] is False
    assert report_inconsistent["reconciliation"]["unattributed_overhead_cycles"] == -280_000
    assert "Inconsistency" in report_inconsistent["reconciliation"]["notes"]


# ==============================================================================
# 8. Adversarial and Negative Input Tests
# ==============================================================================


def test_adversarial_and_negative_inputs() -> None:
    """Verify validation strictly rejects negative cycles, booleans, forbidden labels, and duplicate step IDs."""
    # Negative cycles in OverheadCost
    with pytest.raises(ValueError, match="must be non-negative"):
        OverheadCost("setup", -500)

    # Boolean passed for cycle count
    with pytest.raises(TypeError, match="must be an integer, got bool"):
        OverheadCost("setup", True)

    # Forbidden [device] label
    with pytest.raises(ValueError, match="forbidden"):
        OverheadCost("setup", 1000, label="[device]")

    # Invalid clock frequency
    with pytest.raises(ValueError, match="positive finite number"):
        ReplyLatencyModel(
            setup=OverheadCost("setup", 10),
            evaluator=OverheadCost("evaluator", 10),
            transfer=OverheadCost("transfer", 10),
            termination=OverheadCost("termination", 10),
            steps=[],
            target_clock_hz=0,
        )

    # Duplicate step IDs
    with pytest.raises(ValueError, match="unique"):
        ReplyLatencyModel(
            setup=OverheadCost("setup", 10),
            evaluator=OverheadCost("evaluator", 10),
            transfer=OverheadCost("transfer", 10),
            termination=OverheadCost("termination", 10),
            steps=[StepCost("dup_step", 100), StepCost("dup_step", 200)],
        )


# ==============================================================================
# 9. Slot-Token Rewrite Preview Integration (R70)
# ==============================================================================


def test_slot_token_rewrite_integration() -> None:
    """Verify slot-token length adjustments (R70) update reply steps and evaluator cost."""
    # Assume an initial 5-step generation
    initial_steps = [StepCost(f"step_{i}", base_token_cycles=1_000_000) for i in range(5)]

    # Slot token rewrite preview where 5 tokens collapse to 3 tokens (2 tokens saved),
    # but an expression evaluation overhead of 25_000 cycles is required.
    slot_preview = {
        "status": "resolvable",
        "original_token_length": 5,
        "rewrite_token_length_including_overhead": 3,
        "token_savings": 2,
    }

    adj_steps, adj_meta, evaluator_cost = apply_slot_token_rewrite(
        initial_steps,
        slot_preview,
        evaluator_cycles=25_000,
    )

    assert len(adj_steps) == 3
    assert adj_meta.original_token_count == 5
    assert adj_meta.rewritten_token_count == 3
    assert adj_meta.token_savings == 2
    assert evaluator_cost.cycles == 25_000

    # Feed adjusted steps into latency model
    setup = OverheadCost("setup", 50_000)
    transfer = OverheadCost("transfer", 10_000)
    termination = OverheadCost("termination", 5_000)

    model = ReplyLatencyModel(
        setup=setup,
        evaluator=evaluator_cost,
        transfer=transfer,
        termination=termination,
        steps=adj_steps,
        slot_token_adjustment=adj_meta,
    )
    report = model.evaluate()

    # 3 steps * 1_000_000 = 3_000_000
    # Overheads = 50_000 + 25_000 + 10_000 + 5_000 = 90_000
    # Total = 3_090_000
    assert report["total_cycles"] == 3_090_000
    assert report["summary"]["step_count"] == 3
    assert report["slot_token_adjustment"]["token_savings"] == 2


# ==============================================================================
# 10. CLI Invocation and Error Codes
# ==============================================================================


def test_cli_execution_and_exit_codes(tmp_path: Path) -> None:
    """Verify CLI exit 0 on valid inputs and exit 2 on invalid inputs."""
    valid_input = {
        "setup": {"cycles": 100_000, "label": "[CEmu-standin-rom]"},
        "evaluator": {"cycles": 20_000, "label": "[ESTIMATE]"},
        "transfer": {"cycles": 10_000, "label": "[CEmu-standin-rom]"},
        "termination": {"cycles": 5_000, "label": "[CEmu-standin-rom]"},
        "steps": [
            {"step_id": "s0", "base_token_cycles": 1_200_000, "constrained_cycles": 15_000},
            {"step_id": "s1", "base_token_cycles": 1_100_000, "fallback_cycles": 50_000},
        ],
    }

    input_file = tmp_path / "valid_input.json"
    output_file = tmp_path / "output_report.json"
    input_file.write_text(json.dumps(valid_input), encoding="utf-8")

    # Run CLI
    exit_code = main(["--input", str(input_file), "--output", str(output_file)])
    assert exit_code == 0
    assert output_file.exists()

    result = json.loads(output_file.read_text(encoding="utf-8"))
    assert result["total_cycles"] == 100_000 + 20_000 + 10_000 + 5_000 + (1_200_000 + 15_000) + (1_100_000 + 50_000)
    assert result["status"] == "reconciled"

    # Test error exit code on invalid file
    invalid_file = tmp_path / "invalid.json"
    invalid_file.write_text(json.dumps({"setup": {"cycles": -999}}), encoding="utf-8")
    err_exit_code = main(["--input", str(invalid_file)])
    assert err_exit_code == 2

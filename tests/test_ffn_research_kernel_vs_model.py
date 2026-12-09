"""Tests for R112 kernel versus in-model timing comparison [host].

Verifies:
- Label mixing refused under strict policy and separate label preservation
- Missing side -> unknown (None, never 0)
- Null versus zero (0.0 cycles finite zero vs None unmeasured boundary)
- Hand-computed toy join with exact numeric references
- Incompatible units refused (CPU cycles vs 32kHz ticks)
- Adversarial and negative cases (negative cycles, non-numeric, total < kernel sum)
- Disappearing gains analysis and strict prohibition of isolated win promotion (R112 gate)
- CLI end-to-end execution and CSV/JSON output formats
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from compiler.estimate_kernel_cycles import ESTIMATE_LABEL
from tools.ffn_observatory.research.emulator import (
    MEASUREMENT_LABEL as CEMU_MEASUREMENT_LABEL,
)
from tools.ffn_observatory.research.kernel_cycles import (
    UNIT_CPU_CYCLES_48MHZ,
    UNIT_TIMER2_TICKS_32768HZ,
    LayerKernelSelection,
    build_kernel_cycle_report,
)
from tools.ffn_observatory.research.kernel_vs_model import (
    LAYER_STATUS_INCOMPATIBLE_UNITS,
    LAYER_STATUS_MATCHED,
    LAYER_STATUS_MISSING_KERNEL,
    LAYER_STATUS_MISSING_MODEL,
    LAYER_STATUS_MODEL_UNKNOWN,
    STATUS_COMPLETED,
    STATUS_INCONSISTENT,
    STATUS_REFUSED,
    ForbiddenPromotionError,
    LabelMixingRefusedError,
    analyze_disappearing_gains,
    join_kernel_and_model_timings,
    main,
    report_to_csv,
)

# Independent hand-computed reference values (from R44 plain-C cost model):
# Layer 0 (2x3): 6 * 618.622 + 3 * 3041.966 = 3711.732 + 9125.898 = 12837.630 cycles.
TOY_LAYER0_KERNEL_CYCLES = 12837.630
TOY_LAYER0_MODEL_CYCLES = 15000.0
TOY_LAYER0_OVERHEAD = 15000.0 - 12837.630  # 2162.370
TOY_LAYER0_RATIO = 2162.370 / 15000.0      # 0.144158
TOY_LAYER0_FRACTION = 12837.630 / 15000.0  # 0.855842

# Layer 1 (3x1): 3 * 618.622 + 1 * 3041.966 = 1855.866 + 3041.966 = 4897.832 cycles.
TOY_LAYER1_KERNEL_CYCLES = 4897.832
TOY_LAYER1_MODEL_CYCLES = 6000.0
TOY_LAYER1_OVERHEAD = 6000.0 - 4897.832    # 1102.168
TOY_LAYER1_RATIO = 1102.168 / 6000.0       # 0.1836946666...
TOY_LAYER1_FRACTION = 4897.832 / 6000.0    # 0.8163053333...

# Full-model totals:
TOY_TOTAL_KERNEL_CYCLES = 17735.462
TOY_TOTAL_MODEL_LAYERS = 21000.0
TOY_TOTAL_MODEL_CYCLES = 30000.0
TOY_TOTAL_OVERHEAD = 30000.0 - 17735.462   # 12264.538
TOY_TOTAL_OVERHEAD_RATIO = 12264.538 / 30000.0  # 0.4088179333...
TOY_KERNEL_MODEL_FRACTION = 17735.462 / 30000.0 # 0.5911820666...
TOY_UNATTRIBUTED_MODEL = 30000.0 - 21000.0      # 9000.0


def _build_toy_kernel_report() -> dict:
    selections = [
        LayerKernelSelection("layer_0_dense", "plain_c_dense_int8", 2, 3),
        LayerKernelSelection("layer_1_dense", "plain_c_dense_int8", 3, 1),
    ]
    return build_kernel_cycle_report(selections)


def _build_toy_model_timing() -> dict:
    return {
        "label": CEMU_MEASUREMENT_LABEL,
        "total_cycles": TOY_TOTAL_MODEL_CYCLES,
        "layer_timings": [
            {"layer_name": "layer_0_dense", "cycles": int(TOY_LAYER0_MODEL_CYCLES), "unit": UNIT_CPU_CYCLES_48MHZ},
            {"layer_name": "layer_1_dense", "cycles": int(TOY_LAYER1_MODEL_CYCLES), "unit": UNIT_CPU_CYCLES_48MHZ},
        ],
    }


# ==============================================================================
# 1. Hand-Computed Join Test
# ==============================================================================


def test_hand_computed_toy_join_matches_exact_reference() -> None:
    """Verify hand-computed join between R44 plain-C kernel estimates and R111 full-model CEmu timing."""
    kernel_report = _build_toy_kernel_report()
    model_timing = _build_toy_model_timing()

    join = join_kernel_and_model_timings(kernel_report, model_timing)

    assert join.status == STATUS_COMPLETED
    assert join.kernel_label == ESTIMATE_LABEL
    assert join.model_label == CEMU_MEASUREMENT_LABEL
    assert join.comparison_label == f"{ESTIMATE_LABEL} vs {CEMU_MEASUREMENT_LABEL}"
    assert join.is_mixed_label is True
    assert join.promotes_isolated_win_as_e2e is False
    assert join.unit == UNIT_CPU_CYCLES_48MHZ

    # Verify model-wide totals
    assert join.total_kernel_cycles == pytest.approx(TOY_TOTAL_KERNEL_CYCLES, abs=1e-3)
    assert join.total_model_cycles == pytest.approx(TOY_TOTAL_MODEL_CYCLES, abs=1e-3)
    assert join.total_model_layer_cycles == pytest.approx(TOY_TOTAL_MODEL_LAYERS, abs=1e-3)
    assert join.total_integration_overhead_cycles == pytest.approx(TOY_TOTAL_OVERHEAD, abs=1e-3)
    assert join.total_integration_overhead_ratio == pytest.approx(TOY_TOTAL_OVERHEAD_RATIO, abs=1e-6)
    assert join.kernel_fraction_of_model == pytest.approx(TOY_KERNEL_MODEL_FRACTION, abs=1e-6)
    assert join.unattributed_model_overhead_cycles == pytest.approx(TOY_UNATTRIBUTED_MODEL, abs=1e-3)

    # Verify per-layer joins
    assert len(join.layer_joins) == 2
    l0 = next(lj for lj in join.layer_joins if lj.layer_name == "layer_0_dense")
    assert l0.layer_status == LAYER_STATUS_MATCHED
    assert l0.kernel_cycles == pytest.approx(TOY_LAYER0_KERNEL_CYCLES, abs=1e-3)
    assert l0.model_cycles == pytest.approx(TOY_LAYER0_MODEL_CYCLES, abs=1e-3)
    assert l0.integration_overhead_cycles == pytest.approx(TOY_LAYER0_OVERHEAD, abs=1e-3)
    assert l0.integration_overhead_ratio == pytest.approx(TOY_LAYER0_RATIO, abs=1e-6)
    assert l0.kernel_fraction_of_layer == pytest.approx(TOY_LAYER0_FRACTION, abs=1e-6)

    l1 = next(lj for lj in join.layer_joins if lj.layer_name == "layer_1_dense")
    assert l1.layer_status == LAYER_STATUS_MATCHED
    assert l1.kernel_cycles == pytest.approx(TOY_LAYER1_KERNEL_CYCLES, abs=1e-3)
    assert l1.model_cycles == pytest.approx(TOY_LAYER1_MODEL_CYCLES, abs=1e-3)
    assert l1.integration_overhead_cycles == pytest.approx(TOY_LAYER1_OVERHEAD, abs=1e-3)
    assert l1.integration_overhead_ratio == pytest.approx(TOY_LAYER1_RATIO, abs=1e-6)
    assert l1.kernel_fraction_of_layer == pytest.approx(TOY_LAYER1_FRACTION, abs=1e-6)


# ==============================================================================
# 2. Missing Side -> Unknown Test
# ==============================================================================


def test_missing_layer_on_either_side_yields_unknown() -> None:
    """Verify that a layer missing on either side yields None (unknown) overhead, never 0."""
    kernel_input = [
        {"layer_name": "layer_common", "kernel_name": "plain_c_dense_int8", "cycles": 1000.0, "unit": UNIT_CPU_CYCLES_48MHZ, "label": ESTIMATE_LABEL},
        {"layer_name": "layer_only_in_kernel", "kernel_name": "plain_c_dense_int8", "cycles": 500.0, "unit": UNIT_CPU_CYCLES_48MHZ, "label": ESTIMATE_LABEL},
    ]
    model_input = {
        "label": CEMU_MEASUREMENT_LABEL,
        "total_cycles": 8000,
        "layer_timings": [
            {"layer_name": "layer_common", "cycles": 2000, "unit": UNIT_CPU_CYCLES_48MHZ},
            {"layer_name": "layer_only_in_model", "cycles": 1500, "unit": UNIT_CPU_CYCLES_48MHZ},
        ],
    }

    join = join_kernel_and_model_timings(kernel_input, model_input, allow_lower_bound=False)

    assert join.matched_layer_count == 1
    assert join.missing_kernel_count == 1
    assert join.missing_model_count == 1

    common = next(lj for lj in join.layer_joins if lj.layer_name == "layer_common")
    assert common.layer_status == LAYER_STATUS_MATCHED
    assert common.integration_overhead_cycles == 1000.0

    in_kernel_only = next(lj for lj in join.layer_joins if lj.layer_name == "layer_only_in_kernel")
    assert in_kernel_only.layer_status == LAYER_STATUS_MISSING_MODEL
    assert in_kernel_only.model_cycles is None
    assert in_kernel_only.integration_overhead_cycles is None  # NOT 0!

    in_model_only = next(lj for lj in join.layer_joins if lj.layer_name == "layer_only_in_model")
    assert in_model_only.layer_status == LAYER_STATUS_MISSING_KERNEL
    assert in_model_only.kernel_cycles is None
    assert in_model_only.integration_overhead_cycles is None  # NOT 0!

    # Model-wide overhead without lower bound is None because of missing layers
    assert join.total_integration_overhead_cycles is None
    assert join.is_lower_bound is False

    # With allow_lower_bound=True, lower bound is computed and marked
    join_lb = join_kernel_and_model_timings(kernel_input, model_input, allow_lower_bound=True)
    assert join_lb.total_integration_overhead_cycles is not None
    assert join_lb.is_lower_bound is True


# ==============================================================================
# 3. Null versus Zero Test
# ==============================================================================


def test_null_versus_zero_overhead_is_strictly_distinguished() -> None:
    """Verify that a legitimate 0-cycle boundary produces 0.0 overhead, while None produces unknown."""
    # Subtest A: Exact 0.0 cycles (real 0, e.g. instantaneous identity layer)
    zero_kernel = [{"layer_name": "identity_layer", "cycles": 0.0, "unit": UNIT_CPU_CYCLES_48MHZ, "label": ESTIMATE_LABEL}]
    zero_model = {"total_cycles": 100, "layer_timings": [{"layer_name": "identity_layer", "cycles": 0, "unit": UNIT_CPU_CYCLES_48MHZ}]}

    join_zero = join_kernel_and_model_timings(zero_kernel, zero_model)
    lj_zero = join_zero.layer_joins[0]
    assert lj_zero.integration_overhead_cycles == 0.0
    assert lj_zero.integration_overhead_ratio == 0.0
    assert lj_zero.kernel_fraction_of_layer == 0.0
    assert lj_zero.is_unknown is False

    # Subtest B: Null cycles (unmeasured or unexposed boundary)
    null_kernel = [{"layer_name": "unmeasured_layer", "cycles": None, "unit": UNIT_CPU_CYCLES_48MHZ, "label": "unknown"}]
    null_model = {"total_cycles": 100, "layer_timings": [{"layer_name": "unmeasured_layer", "cycles": 50, "unit": UNIT_CPU_CYCLES_48MHZ}]}

    join_null = join_kernel_and_model_timings(null_kernel, null_model)
    lj_null = join_null.layer_joins[0]
    assert lj_null.integration_overhead_cycles is None
    assert lj_null.is_unknown is True

    # Subtest C: Model boundary unexposed (None)
    model_unexposed = {"total_cycles": 100, "layer_timings": [{"layer_name": "layer_x", "cycles": None, "unit": UNIT_CPU_CYCLES_48MHZ}]}
    kernel_x = [{"layer_name": "layer_x", "cycles": 20.0, "unit": UNIT_CPU_CYCLES_48MHZ, "label": ESTIMATE_LABEL}]
    join_unexposed = join_kernel_and_model_timings(kernel_x, model_unexposed)
    lj_unexposed = join_unexposed.layer_joins[0]
    assert lj_unexposed.layer_status == LAYER_STATUS_MODEL_UNKNOWN
    assert lj_unexposed.integration_overhead_cycles is None


# ==============================================================================
# 4. Label Mixing Refusal Test
# ==============================================================================


def test_refuse_mixed_labels_under_strict_policy() -> None:
    """Verify that strict label policy refuses mixing [ESTIMATE] with [CEmu-standin-rom]."""
    kernel_report = _build_toy_kernel_report()
    model_timing = _build_toy_model_timing()

    # Default policy records separate labels honestly
    join = join_kernel_and_model_timings(kernel_report, model_timing, refuse_mixed_labels=False)
    assert join.kernel_label == ESTIMATE_LABEL
    assert join.model_label == CEMU_MEASUREMENT_LABEL
    assert join.is_mixed_label is True

    # Strict policy refuses mixed labels
    with pytest.raises(LabelMixingRefusedError, match="Label mixing refused by policy"):
        join_kernel_and_model_timings(kernel_report, model_timing, refuse_mixed_labels=True)


# ==============================================================================
# 5. Incompatible Units Test
# ==============================================================================


def test_incompatible_units_refused() -> None:
    """Verify that comparing across mismatched cycle units (e.g. 48MHz cycles vs 32kHz ticks) is refused."""
    kernel_input = [
        {"layer_name": "layer_ticks", "kernel_name": "e035_mlt_int8_256x256", "cycles": 5816.0, "unit": UNIT_TIMER2_TICKS_32768HZ, "label": "[CEmu-standin-rom]"}
    ]
    model_input = {
        "label": CEMU_MEASUREMENT_LABEL,
        "total_cycles": 100000,
        "layer_timings": [
            {"layer_name": "layer_ticks", "cycles": 80000, "unit": UNIT_CPU_CYCLES_48MHZ}
        ],
    }

    join = join_kernel_and_model_timings(kernel_input, model_input)
    lj = join.layer_joins[0]
    assert lj.layer_status == LAYER_STATUS_INCOMPATIBLE_UNITS
    assert lj.integration_overhead_cycles is None
    assert "Incompatible units" in (lj.notes or "")
    assert join.status == STATUS_REFUSED


# ==============================================================================
# 6. Adversarial and Negative Tests
# ==============================================================================


def test_adversarial_negative_cycles_rejected() -> None:
    """Verify negative cycle inputs raise ValueError."""
    with pytest.raises(ValueError, match="cannot be negative"):
        join_kernel_and_model_timings(
            [{"layer_name": "bad_layer", "cycles": -10.0, "unit": UNIT_CPU_CYCLES_48MHZ}],
            {"total_cycles": 100, "layer_timings": [{"layer_name": "bad_layer", "cycles": 50, "unit": UNIT_CPU_CYCLES_48MHZ}]},
        )


def test_adversarial_non_numeric_cycles_rejected() -> None:
    """Verify boolean or string cycles raise TypeError."""
    with pytest.raises(TypeError, match="must be a numeric"):
        join_kernel_and_model_timings(
            [{"layer_name": "bad_layer", "cycles": True, "unit": UNIT_CPU_CYCLES_48MHZ}],
            {"total_cycles": 100, "layer_timings": [{"layer_name": "bad_layer", "cycles": 50, "unit": UNIT_CPU_CYCLES_48MHZ}]},
        )


def test_adversarial_inconsistent_measurement_flagged() -> None:
    """Verify that if isolated kernel cycles exceed total model cycles, measurement is marked inconsistent."""
    kernel_input = [{"layer_name": "layer_0", "cycles": 5000.0, "unit": UNIT_CPU_CYCLES_48MHZ, "label": ESTIMATE_LABEL}]
    model_input = {
        "label": CEMU_MEASUREMENT_LABEL,
        "total_cycles": 1000,  # Physically impossible for full model to take less than kernel alone
        "layer_timings": [{"layer_name": "layer_0", "cycles": 800, "unit": UNIT_CPU_CYCLES_48MHZ}],
    }

    join = join_kernel_and_model_timings(kernel_input, model_input)
    assert join.status == STATUS_INCONSISTENT
    assert "Inconsistent measurement" in (join.reason or "")
    assert join.total_integration_overhead_cycles == -4000.0


# ==============================================================================
# 7. Disappearing Gains Gate Test (R112 Gate)
# ==============================================================================


def test_toy_disappearing_gains_gate_exposes_eroded_isolated_win() -> None:
    """R112 Gate Test: Verify that disappearing kernel gains are detected and isolated wins cannot be promoted.

    Independent toy case:
    Baseline:
      Kernel = 1000 cycles
      Non-kernel model operations = 9000 cycles
      Total baseline model = 10000 cycles (kernel is 10% of total)

    Optimized:
      Kernel alone achieves 5.0x speedup -> 200 cycles.
      BUT integration harness overhead increases by 900 cycles (e.g. repacking unaligned data).
      Total optimized model = 200 + 9000 + 900 = 10100 cycles.
      Realized speedup = 10000 / 10100 = 0.9901x (1.0% slowdown!).
    """
    report = analyze_disappearing_gains(
        baseline_kernel_cycles=1000.0,
        optimized_kernel_cycles=200.0,
        baseline_model_cycles=10000.0,
        optimized_model_cycles=10100.0,
        baseline_layer_overhead_cycles=500.0,
        optimized_layer_overhead_cycles=1400.0,
        claim_e2e_from_isolated=False,
    )

    assert report.isolated_kernel_speedup == 5.0
    assert report.realized_e2e_speedup == pytest.approx(10000.0 / 10100.0, abs=1e-5)
    assert report.realized_e2e_speedup < 1.0  # Net slowdown!
    assert report.gains_disappeared is True
    assert report.promotes_isolated_win_as_e2e is False
    assert report.integration_overhead_growth_cycles == 900.0
    assert any("Disappearing gains detected" in note for note in report.notes)

    # Amdahl Law limit verification:
    # Kernel is 10% of baseline (f_k = 0.10).
    # Even with 5x speedup and 0 added overhead, max theoretical speedup is:
    # 1 / (0.90 + 0.10 / 5) = 1 / 0.92 = 1.086956... (8.7% gain)
    assert report.kernel_fraction_of_baseline == 0.10
    assert report.predicted_amdahl_speedup == pytest.approx(1.0 / 0.92, abs=1e-5)

    # Verification of strict prohibition on promoting isolated wins:
    with pytest.raises(ForbiddenPromotionError, match="Cannot promote isolated kernel win"):
        analyze_disappearing_gains(
            baseline_kernel_cycles=1000.0,
            optimized_kernel_cycles=200.0,
            baseline_model_cycles=10000.0,
            optimized_model_cycles=10100.0,
            claim_e2e_from_isolated=True,
        )


# ==============================================================================
# 8. Serialization and Formats Test
# ==============================================================================


def test_serialization_json_and_csv_roundtrip() -> None:
    """Verify JSON dictionary conversion and CSV formatting."""
    kernel_report = _build_toy_kernel_report()
    model_timing = _build_toy_model_timing()

    join = join_kernel_and_model_timings(kernel_report, model_timing)
    d = join.to_dict()

    assert json.loads(json.dumps(d)) == d

    csv_text = report_to_csv(join)
    assert "layer_name,kernel_name,kernel_cycles" in csv_text
    assert "layer_0_dense" in csv_text
    assert "layer_1_dense" in csv_text


# ==============================================================================
# 9. CLI End-to-End Test
# ==============================================================================


def test_cli_execution_with_files(tmp_path: Path) -> None:
    """Verify CLI accepts file paths, enforces policies, and writes valid artifacts."""
    kernel_path = tmp_path / "kernel.json"
    model_path = tmp_path / "model.json"
    output_path = tmp_path / "joined.json"

    kernel_path.write_text(json.dumps(_build_toy_kernel_report()), encoding="utf-8")
    model_path.write_text(json.dumps(_build_toy_model_timing()), encoding="utf-8")

    # Success run
    exit_code = main(["--kernel", str(kernel_path), "--model", str(model_path), "--output", str(output_path)])
    assert exit_code == 0
    assert output_path.is_file()
    data = json.loads(output_path.read_text(encoding="utf-8"))
    assert data["status"] == STATUS_COMPLETED

    # Refuse mixed labels run -> exit 2
    exit_refuse = main(["--kernel", str(kernel_path), "--model", str(model_path), "--refuse-mixed-labels"])
    assert exit_refuse == 2

    # Disappearing gains demo run
    exit_demo = main(["--check-disappearing-gains"])
    assert exit_demo == 0

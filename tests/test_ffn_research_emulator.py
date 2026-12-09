"""Tests for R111 CEmu full-model token timing harness.

Includes:
- Fast unit tests on recorded fixtures (parsed result blocks and reconciliation)
- Null-versus-zero test (unmeasured/missing boundary -> None vs real 0 cycles)
- Adversarial / negative tests (negative cycles, total < sum of parts, absent full-model)
- Independent reference calculations (hand-computed sums and overhead ratios)
- Real CEmu execution test marked @pytest.mark.emulator
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.ffn_observatory.research.emulator import (
    MEASUREMENT_LABEL,
    ROM_LABEL,
    compute_sha256_of_file,
    main,
    parse_timing_fixture_dict,
    reconcile_cycle_boundaries,
    run_cemu_timing_harness,
)

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
CEMU_HEADLESS_PATH = REPOSITORY_ROOT / "third_party/CEmu/tests/autotester/cemu-headless"
SELFTEST_PROGRAM_PATH = REPOSITORY_ROOT / "calc/result_block_selftest/bin/ERSTEST.8xp"


# ==============================================================================
# Fast Unit Tests on Recorded Fixtures
# ==============================================================================


def test_reconciliation_with_complete_layer_boundaries_and_overhead() -> None:
    """Fixture with 6 layers and total cycle count: verify exact sum, overhead and ratio."""
    # Independent hand-computed reference values:
    # 6 layers: 1_100_000, 1_250_000, 1_150_000, 1_300_000, 1_200_000, 1_400_000
    # sum = 7_400_000
    # total = 8_000_000
    # unattributed_overhead = 8_000_000 - 7_400_000 = 600_000
    # ratio = 600_000 / 8_000_000 = 0.075 (7.5%)
    total_cycles = 8_000_000
    layer_cycles = {
        "layer_0": 1_100_000,
        "layer_1": 1_250_000,
        "layer_2": 1_150_000,
        "layer_3": 1_300_000,
        "layer_4": 1_200_000,
        "layer_5": 1_400_000,
    }

    record = reconcile_cycle_boundaries(total_cycles, layer_cycles)

    assert not record.has_missing_boundaries
    assert record.reconciled
    assert record.total_cycles == 8_000_000
    assert record.sum_of_parts_cycles == 7_400_000
    assert record.unattributed_overhead_cycles == 600_000
    assert record.overhead_ratio == pytest.approx(0.075, abs=1e-6)
    assert record.unit == "cpu_cycles_48mhz"
    assert "explicit unattributed overhead" in record.notes


def test_null_versus_zero_cycle_boundary_distinction() -> None:
    """Null vs Zero test: missing/undefined boundary yields None overhead, real 0 yields finite overhead."""
    total_cycles = 1_000_000

    # Case 1: All boundaries are defined, one layer is 0 cycles (e.g. skipped or instantaneous)
    parts_with_zero = {
        "layer_0": 400_000,
        "layer_1": 0,  # real mathematical zero
        "layer_2": 500_000,
    }
    rec_zero = reconcile_cycle_boundaries(total_cycles, parts_with_zero)
    assert not rec_zero.has_missing_boundaries
    assert rec_zero.reconciled
    assert rec_zero.sum_of_parts_cycles == 900_000
    assert rec_zero.unattributed_overhead_cycles == 100_000
    assert rec_zero.overhead_ratio == pytest.approx(0.10, abs=1e-6)

    # Case 2: One boundary is missing / unobserved (None)
    parts_with_null = {
        "layer_0": 400_000,
        "layer_1": None,  # unrecorded boundary
        "layer_2": 500_000,
    }
    rec_null = reconcile_cycle_boundaries(total_cycles, parts_with_null)
    assert rec_null.has_missing_boundaries
    assert not rec_null.reconciled
    assert rec_null.sum_of_parts_cycles is None
    # Crucial gate requirement: unattributed overhead must be unknown (None), NEVER 0 or hidden!
    assert rec_null.unattributed_overhead_cycles is None
    assert rec_null.overhead_ratio is None
    assert "Missing cycle boundaries" in rec_null.notes

    # Case 3: Empty parts (no boundaries exposed at all)
    rec_empty = reconcile_cycle_boundaries(total_cycles, {})
    assert rec_empty.has_missing_boundaries
    assert not rec_empty.reconciled
    assert rec_empty.sum_of_parts_cycles is None
    assert rec_empty.unattributed_overhead_cycles is None


def test_adversarial_total_less_than_sum_of_parts() -> None:
    """Adversarial case: total cycles reported is LESS than the sum of layer cycles."""
    # total = 500_000, parts = 300_000 + 400_000 = 700_000
    # This represents an impossible/inconsistent hardware or logging measurement.
    record = reconcile_cycle_boundaries(500_000, {"layer_0": 300_000, "layer_1": 400_000})

    assert not record.has_missing_boundaries
    assert not record.reconciled
    assert record.unattributed_overhead_cycles == -200_000
    assert record.overhead_ratio is None
    assert "Inconsistent measurement" in record.notes
    assert "less than sum of parts" in record.notes


def test_adversarial_negative_cycles_raise_value_error() -> None:
    """Adversarial case: negative cycle count must be rejected."""
    with pytest.raises(ValueError, match="total_cycles cannot be negative"):
        reconcile_cycle_boundaries(-1, {"layer_0": 100})

    with pytest.raises(ValueError, match="cannot be negative"):
        reconcile_cycle_boundaries(100, {"layer_0": -5})


def test_parse_timing_fixture_dict_end_to_end(tmp_path: Path) -> None:
    """Verify parsing a recorded CEmu fixture JSON into TimingArtifact."""
    fixture = {
        "timestamp_utc": "2026-11-13T12:00:00Z",
        "git_commit": "abcdef1234567890",
        "rom_sha256": "ef2ef036b2adc67560c555208cf642763dd346b57242cd233df8399bdaee4b70",
        "cemu_status_line": "OK status device=0 revision=2 python=0 run-rate=1000",
        "total_cycles": 10_000_000,
        "layer_cycles": {
            "layer_0": 2_000_000,
            "layer_1": 2_500_000,
            "layer_2": 2_200_000,
            "layer_3": 2_300_000,
        },
        "token_cycles": [2_500_000, 2_500_000, 2_500_000, 2_500_000],
    }
    fixture_path = tmp_path / "recorded_fixture.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")

    artifact = parse_timing_fixture_dict(fixture)

    assert artifact.schema_version == "ffn_cemu_timing_artifact_v1"
    assert artifact.label == MEASUREMENT_LABEL
    assert artifact.label != "[device]"
    assert artifact.status == "completed"
    assert artifact.git_commit == "abcdef1234567890"

    # Reconciliation check:
    # parts sum = 2_000_000 + 2_500_000 + 2_200_000 + 2_300_000 = 9_000_000
    # overhead = 10_000_000 - 9_000_000 = 1_000_000 (10%)
    assert artifact.reconciliation.reconciled
    assert artifact.reconciliation.sum_of_parts_cycles == 9_000_000
    assert artifact.reconciliation.unattributed_overhead_cycles == 1_000_000
    assert artifact.reconciliation.overhead_ratio == pytest.approx(0.10, abs=1e-6)

    # Instrumentation overhead check
    assert not artifact.instrumentation_overhead.separable
    assert "cannot be separated" in artifact.instrumentation_overhead.disclosure

    # Token timings
    assert len(artifact.token_timings) == 4
    assert len(artifact.layer_timings) == 4


def test_absent_full_model_support_blocks_without_kernel_estimates() -> None:
    """R111 gate: absent full-model support blocks measurement rather than substituting kernel estimates."""
    fake_full_model_path = REPOSITORY_ROOT / "calc/infer_stage3_chat/bin/NONEXISTENT_ECLCHAT.8xp"

    artifact = run_cemu_timing_harness(
        program_path=fake_full_model_path,
        require_full_model=True,
    )

    assert artifact.status == "blocked"
    assert "absent full-model support blocks measurement rather than substituting kernel estimates" in (artifact.reason or "")
    assert artifact.label == MEASUREMENT_LABEL
    assert artifact.reconciliation.has_missing_boundaries
    assert artifact.reconciliation.total_cycles is None
    assert artifact.reconciliation.sum_of_parts_cycles is None
    assert artifact.reconciliation.unattributed_overhead_cycles is None
    # Must NOT contain substituted kernel numbers
    assert len(artifact.layer_timings) == 0
    assert len(artifact.token_timings) == 0


def test_cli_fixture_and_strict_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify CLI interface with --fixture and --strict flags."""
    fixture = {
        "timestamp_utc": "2026-11-13T12:00:00Z",
        "git_commit": "deadbeef",
        "total_cycles": 1_000,
        "layer_cycles": {"layer_0": 900},
    }
    fixture_path = tmp_path / "fixture.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
    out_path = tmp_path / "out_artifact.json"

    exit_code = main(["--fixture", str(fixture_path), "--output", str(out_path)])
    assert exit_code == 0
    assert out_path.is_file()

    saved_data = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved_data["reconciliation"]["reconciled"] is True
    assert saved_data["reconciliation"]["unattributed_overhead_cycles"] == 100

    # Default invocation without program: Stage 3 full model is absent -> blocked -> exit code 2 with --strict
    exit_strict = main(["--strict"])
    assert exit_strict == 2


def test_compute_sha256_matches_standard_hash(tmp_path: Path) -> None:
    """Verify SHA-256 helper matches standard hashlib output."""
    test_file = tmp_path / "test.bin"
    payload = b"ECLIPSE Stage 3 Timing Test Payload 2026"
    test_file.write_bytes(payload)

    digest = compute_sha256_of_file(test_file)
    import hashlib

    expected = hashlib.sha256(payload).hexdigest()
    assert digest == expected


# ==============================================================================
# Real CEmu Emulator Tests (@pytest.mark.emulator)
# ==============================================================================


@pytest.mark.emulator
def test_real_cemu_execution_with_selftest_program(tmp_path: Path) -> None:
    """Execute a real program in headless CEmu, decode RAM result block, and produce timing artifact."""
    if not CEMU_HEADLESS_PATH.is_file():
        pytest.skip("cemu-headless binary missing")
    if not STAND_IN_ROM_PATH.is_file():
        pytest.skip("stand-in ROM missing")
    if not SELFTEST_PROGRAM_PATH.is_file():
        pytest.skip("selftest program missing")

    artifact = run_cemu_timing_harness(
        program_path=SELFTEST_PROGRAM_PATH,
        rom_path=STAND_IN_ROM_PATH,
        cemu_headless_path=CEMU_HEADLESS_PATH,
        work_directory=tmp_path / "cemu_selftest",
        max_emulated_milliseconds=15_000,
    )

    assert artifact.status == "completed"
    assert artifact.label == "[CEmu-standin-rom]"
    assert artifact.label != "[device]"
    assert artifact.fingerprint is not None
    assert artifact.fingerprint.rom_label == ROM_LABEL
    assert artifact.fingerprint.rom_sha256 == compute_sha256_of_file(STAND_IN_ROM_PATH)
    assert artifact.fingerprint.program_sha256 == compute_sha256_of_file(SELFTEST_PROGRAM_PATH)
    assert artifact.fingerprint.program_size_bytes == SELFTEST_PROGRAM_PATH.stat().st_size

    # Check decoded result block from CEmu run
    assert artifact.cemu_run is not None
    assert artifact.cemu_run["run_status"] == "COMPLETE"
    assert artifact.cemu_run["entries"]["test_value"] == 12345
    assert artifact.cemu_run["entries"]["struct_bytes"] == 1326

    # In ERSTEST, no layer boundaries are exposed, so missing boundaries -> unknown overhead
    assert artifact.reconciliation.has_missing_boundaries
    assert artifact.reconciliation.sum_of_parts_cycles is None
    assert artifact.reconciliation.unattributed_overhead_cycles is None
    assert artifact.reconciliation.total_cycles is not None
    assert artifact.reconciliation.total_cycles > 0

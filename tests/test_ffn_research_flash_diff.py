"""Tests for R115 Flash/archive size diff and candidate artifact comparison.

Acceptance gates:
- Hand-computed diff with independent verification
- Alignment rounding cases (per-artifact byte alignment and sector boundaries)
- Unknown overhead propagation and null-versus-zero distinctions
- Excluded files disclosure
- Adversarial and negative cases
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.archive_sector_model import (
    SECTOR_BYTES,
    USABLE_SECTORS_IN_CEMU_STANDIN_ROM,
    align_size,
    simulate_sector_packing,
)
from tools.ffn_observatory.research.flash_size_diff import (
    Artifact,
    RamAllocation,
    account_candidate_package,
    diff_candidate_packages,
    main,
    render_text_diff,
)

# ==============================================================================
# 1. Hand-computed candidate diff (analytic expected values)
# ==============================================================================


def test_hand_computed_candidate_diff(tmp_path: Path):
    """Independent hand-computed verification of candidate size diff."""
    # Create baseline files
    b_code = tmp_path / "base_prog.bin"
    b_code.write_bytes(b"C" * 12000)
    b_av1 = tmp_path / "base_av1.bin"
    b_av1.write_bytes(b"1" * 30000)
    b_av2 = tmp_path / "base_av2.bin"
    b_av2.write_bytes(b"2" * 25000)
    b_tok = tmp_path / "base_tok.bin"
    b_tok.write_bytes(b"T" * 5000)
    b_meta = tmp_path / "base_meta.bin"
    b_meta.write_bytes(b"M" * 1500)

    # Baseline package
    baseline = {
        "name": "baseline_v1",
        "profile": {"version": "ti84pce_v1", "archive_capacity_bytes": 100000, "ram_capacity_bytes": 32000},
        "artifacts": [
            {"name": "engine", "path": str(b_code), "category": "code", "storage": "archive", "alignment_bytes": 1},
            {"name": "weights_l0", "path": str(b_av1), "category": "model_appvars", "storage": "archive", "appvar": True, "layer": 0},
            {"name": "weights_l1", "path": str(b_av2), "category": "model_appvars", "storage": "archive", "appvar": True, "layer": 1},
            {"name": "tokenizer", "path": str(b_tok), "category": "tokenizer", "storage": "archive"},
            {"name": "layout", "path": str(b_meta), "category": "metadata", "storage": "archive"},
            {"name": "host_log", "size_bytes": 800, "category": "other", "storage": "excluded", "exclusion_reason": "host debug log"},
        ],
        "ram_allocations": [
            {"name": "kv_cache", "size_bytes": 10000, "start": 0, "end": 4},
            {"name": "scratch", "size_bytes": 6000, "start": 1, "end": 3},
        ],
        "packaging_overhead_bytes": 200,
        "runtime_overhead_bytes": 500,
    }

    # Candidate files
    c_code = tmp_path / "cand_prog.bin"
    c_code.write_bytes(b"C" * 13500)
    c_av1 = tmp_path / "cand_av1.bin"
    c_av1.write_bytes(b"1" * 28000)
    c_av2 = tmp_path / "cand_av2.bin"
    c_av2.write_bytes(b"2" * 24000)
    c_av3 = tmp_path / "cand_av3.bin"
    c_av3.write_bytes(b"3" * 4000)
    c_meta = tmp_path / "cand_meta.bin"
    c_meta.write_bytes(b"M" * 2000)

    # Candidate package
    candidate = {
        "name": "candidate_v2",
        "profile": {"version": "ti84pce_v1", "archive_capacity_bytes": 100000, "ram_capacity_bytes": 32000},
        "artifacts": [
            {"name": "engine", "path": str(c_code), "category": "code", "storage": "archive", "alignment_bytes": 1},
            {"name": "weights_l0", "path": str(c_av1), "category": "model_appvars", "storage": "archive", "appvar": True, "layer": 0},
            {"name": "weights_l1", "path": str(c_av2), "category": "model_appvars", "storage": "archive", "appvar": True, "layer": 1},
            {"name": "weights_l2", "path": str(c_av3), "category": "model_appvars", "storage": "archive", "appvar": True, "layer": 2},
            {"name": "tokenizer", "path": str(b_tok), "category": "tokenizer", "storage": "archive"},
            {"name": "layout", "path": str(c_meta), "category": "metadata", "storage": "archive"},
            {"name": "host_log", "size_bytes": 800, "category": "other", "storage": "excluded", "exclusion_reason": "host debug log"},
            {"name": "eval_bench", "size_bytes": 1200, "category": "other", "storage": "excluded", "exclusion_reason": "evaluation script"},
        ],
        "ram_allocations": [
            {"name": "kv_cache", "size_bytes": 9000, "start": 0, "end": 4},
            {"name": "scratch", "size_bytes": 5000, "start": 1, "end": 3},
        ],
        "packaging_overhead_bytes": 250,
        "runtime_overhead_bytes": 400,
    }

    diff_report = diff_candidate_packages(baseline, candidate)

    # Independent hand calculations:
    # Baseline:
    # code = 12000
    # model_appvars = 30000 + 25000 = 55000
    # tokenizer = 5000
    # metadata = 1500
    # other = 0
    # total serialized = 12000 + 55000 + 5000 + 1500 = 73500
    # AppVars: 30000 + 25000 = 55000 <= 65536 -> 1 sector used (65536 B).
    # sector slack = 65536 - 55000 = 10536.
    # Peak RAM: [0, 4) 10000; [1, 3) 6000 -> max at t in [1, 3) is 16000.
    # Excluded: 800.
    b_acc = diff_report["baseline_summary"]
    assert b_acc["categories_serialized_bytes"]["code"] == 12000
    assert b_acc["categories_serialized_bytes"]["model_appvars"] == 55000
    assert b_acc["categories_serialized_bytes"]["tokenizer"] == 5000
    assert b_acc["categories_serialized_bytes"]["metadata"] == 1500
    assert b_acc["total_serialized_bytes"] == 73500
    assert b_acc["archive_allocated_sectors"] == 1
    assert b_acc["allocated_archive_flash_bytes"] == 65536
    assert b_acc["sector_slack_bytes"] == 10536
    assert b_acc["peak_simultaneous_ram_bytes"] == 16000
    assert b_acc["excluded_bytes_total"] == 800
    assert b_acc["fit_status"] == "fits"

    # Candidate:
    # code = 13500
    # model_appvars = 28000 + 24000 + 4000 = 56000
    # tokenizer = 5000
    # metadata = 2000
    # total serialized = 13500 + 56000 + 5000 + 2000 = 76500
    # AppVars: 28000 + 24000 + 4000 = 56000 <= 65536 -> 1 sector used (65536 B).
    # sector slack = 65536 - 56000 = 9536.
    # Peak RAM: [0, 4) 9000; [1, 3) 5000 -> max at t in [1, 3) is 14000.
    # Excluded: 800 + 1200 = 2000.
    c_acc = diff_report["candidate_summary"]
    assert c_acc["categories_serialized_bytes"]["code"] == 13500
    assert c_acc["categories_serialized_bytes"]["model_appvars"] == 56000
    assert c_acc["categories_serialized_bytes"]["tokenizer"] == 5000
    assert c_acc["categories_serialized_bytes"]["metadata"] == 2000
    assert c_acc["total_serialized_bytes"] == 76500
    assert c_acc["archive_allocated_sectors"] == 1
    assert c_acc["allocated_archive_flash_bytes"] == 65536
    assert c_acc["sector_slack_bytes"] == 9536
    assert c_acc["peak_simultaneous_ram_bytes"] == 14000
    assert c_acc["excluded_bytes_total"] == 2000
    assert c_acc["fit_status"] == "fits"

    # Hand-computed Deltas:
    d = diff_report["diff"]
    assert d["delta_categories_serialized_bytes"]["code"] == 13500 - 12000 == 1500
    assert d["delta_categories_serialized_bytes"]["model_appvars"] == 56000 - 55000 == 1000
    assert d["delta_categories_serialized_bytes"]["tokenizer"] == 5000 - 5000 == 0
    assert d["delta_categories_serialized_bytes"]["metadata"] == 2000 - 1500 == 500
    assert d["delta_total_serialized_bytes"] == 76500 - 73500 == 3000

    assert d["delta_archive_allocated_sectors"] == 0
    assert d["delta_allocated_archive_flash_bytes"] == 0
    assert d["delta_sector_slack_bytes"] == 9536 - 10536 == -1000

    assert d["delta_packaging_overhead_bytes"] == 250 - 200 == 50
    assert d["delta_peak_ram_bytes"] == 14000 - 16000 == -2000
    assert d["delta_runtime_overhead_bytes"] == 400 - 500 == -100
    assert d["delta_excluded_bytes"] == 2000 - 800 == 1200

    # Artifact level changes
    changes = diff_report["artifact_changes"]
    assert changes["added_count"] == 1
    assert changes["added"][0]["name"] == "weights_l2"
    assert changes["removed_count"] == 0
    # Modified: engine (12000->13500), weights_l0 (30000->28000), weights_l1 (25000->24000), layout (1500->2000)
    assert changes["modified_count"] == 4
    # Unchanged: tokenizer (5000)
    assert changes["unchanged_count"] == 1
    assert changes["unchanged"] == ["tokenizer"]


# ==============================================================================
# 2. Alignment rounding cases: byte-alignment and sector boundaries
# ==============================================================================


def test_per_artifact_alignment_rounding_math():
    """Verify align_size upwards rounding across various power-of-two and arbitrary alignments."""
    assert align_size(0, 1) == 0
    assert align_size(0, 4) == 0
    assert align_size(1, 4) == 4
    assert align_size(4, 4) == 4
    assert align_size(5, 4) == 8
    assert align_size(7, 4) == 8
    assert align_size(8, 4) == 8
    assert align_size(1, 256) == 256
    assert align_size(255, 256) == 256
    assert align_size(256, 256) == 256
    assert align_size(257, 256) == 512
    assert align_size(65535, 65536) == 65536
    assert align_size(65536, 65536) == 65536


def test_alignment_rounding_distinguishes_serialized_from_allocated_flash():
    """Test where serialized size difference is modest, but sector alignment causes large flash difference."""
    # Baseline: Two AppVars of 35000 bytes each.
    # In next-fit (64KB sectors):
    # AppVar 1: 35000 in sector 1 (slack = 65536 - 35000 = 30536)
    # AppVar 2: 35000 > 30536, starts sector 2 (slack = 65536 - 35000 = 30536)
    # Total sectors = 2; Allocated flash = 131072; Slack = 61072.
    base_pkg = {
        "name": "two_uncoalesced_appvars",
        "profile": {"version": "v1", "usable_sectors": 42},
        "artifacts": [
            {"name": "av1", "size_bytes": 35000, "storage": "archive", "appvar": True, "category": "model_appvars"},
            {"name": "av2", "size_bytes": 35000, "storage": "archive", "appvar": True, "category": "model_appvars"},
        ],
        "packaging_overhead_bytes": 0,
        "runtime_overhead_bytes": 0,
    }

    # Candidate: Consolidated into single AppVar of 60000 bytes.
    # Fits into 1 sector: 60000 <= 65536.
    # Total sectors = 1; Allocated flash = 65536; Slack = 5536.
    cand_pkg = {
        "name": "consolidated_appvar",
        "profile": {"version": "v1", "usable_sectors": 42},
        "artifacts": [
            {"name": "av_coalesced", "size_bytes": 60000, "storage": "archive", "appvar": True, "category": "model_appvars"},
        ],
        "packaging_overhead_bytes": 0,
        "runtime_overhead_bytes": 0,
    }

    diff = diff_candidate_packages(base_pkg, cand_pkg)
    d = diff["diff"]

    # Serialized bytes changed by -10,000 bytes (60000 vs 70000)
    assert d["delta_total_serialized_bytes"] == -10000

    # Allocated flash changed by -65,536 bytes (1 full 64KB sector saved!)
    assert d["delta_archive_allocated_sectors"] == -1
    assert d["delta_allocated_archive_flash_bytes"] == -65536

    # Sector slack decreased by -55,536 bytes (5536 - 61072)
    assert d["delta_sector_slack_bytes"] == -55536
    assert diff["verdict"] == "improved"


def test_byte_alignment_slack_accumulation():
    """Verify per-artifact alignment padding accumulates in alignment_slack_bytes."""
    cand = {
        "name": "aligned_pkg",
        "profile": {"version": "v1"},
        "artifacts": [
            {"name": "code", "size_bytes": 13, "category": "code", "alignment_bytes": 4},   # aligned to 16 (+3)
            {"name": "table", "size_bytes": 17, "category": "metadata", "alignment_bytes": 16}, # aligned to 32 (+15)
            {"name": "raw", "size_bytes": 100, "category": "other", "alignment_bytes": 1},    # aligned to 100 (+0)
        ],
        "packaging_overhead_bytes": 0,
        "runtime_overhead_bytes": 0,
    }
    acc = account_candidate_package(cand)
    assert acc["total_serialized_bytes"] == 13 + 17 + 100 == 130
    assert acc["total_aligned_serialized_bytes"] == 16 + 32 + 100 == 148
    assert acc["alignment_slack_bytes"] == 18


# ==============================================================================
# 3. Null-versus-zero test: missing/unknown vs real zero overhead
# ==============================================================================


def test_null_versus_zero_packaging_overhead():
    """Distinguish measured zero packaging overhead (fits) from unknown packaging overhead (unknown)."""
    base_artifacts = [
        {"name": "prog", "size_bytes": 1000, "category": "code", "storage": "archive"},
        {"name": "av", "size_bytes": 2000, "category": "model_appvars", "storage": "archive", "appvar": True},
    ]

    # Package with real measured 0 overhead
    pkg_zero = {
        "name": "zero_ovh",
        "profile": {"version": "v1", "archive_capacity_bytes": 5000, "ram_capacity_bytes": 2000},
        "artifacts": base_artifacts,
        "packaging_overhead_bytes": 0,  # Real measured 0
        "runtime_overhead_bytes": 0,    # Real measured 0
    }
    acc_zero = account_candidate_package(pkg_zero)
    assert acc_zero["packaging_overhead_bytes"] == 0
    assert acc_zero["archive_capacity_status"] == "fits"
    assert acc_zero["fit_status"] == "fits"

    # Package with missing / unknown (None) overhead
    pkg_unknown = {
        "name": "unknown_ovh",
        "profile": {"version": "v1", "archive_capacity_bytes": 5000, "ram_capacity_bytes": 2000},
        "artifacts": base_artifacts,
        "packaging_overhead_bytes": None,  # Unknown!
        "runtime_overhead_bytes": 0,
    }
    acc_unknown = account_candidate_package(pkg_unknown)
    assert acc_unknown["packaging_overhead_bytes"] is None
    # Gate requirement: missing packaging overhead prevents unconditional fit claims!
    assert acc_unknown["archive_capacity_status"] == "unknown"
    assert acc_unknown["fit_status"] == "unknown"

    # In diff: delta packaging overhead propagates unknown (None)
    diff = diff_candidate_packages(pkg_zero, pkg_unknown)
    assert diff["diff"]["delta_packaging_overhead_bytes"] is None
    assert diff["diff"]["packaging_overhead_propagated_unknown"] is True
    assert diff["unconditional_fit_claimed"] is False
    assert diff["verdict"] == "unknown"


def test_null_versus_zero_runtime_overhead():
    """Distinguish real zero runtime overhead from unknown runtime overhead."""
    pkg_zero = {
        "name": "rt_zero",
        "profile": {"version": "v1", "archive_capacity_bytes": 5000, "ram_capacity_bytes": 2000},
        "artifacts": [],
        "ram_allocations": [{"name": "buf", "size_bytes": 500, "start": 0, "end": 1}],
        "packaging_overhead_bytes": 0,
        "runtime_overhead_bytes": 0,
    }
    assert account_candidate_package(pkg_zero)["ram_capacity_status"] == "fits"

    pkg_unknown = {
        "name": "rt_unknown",
        "profile": {"version": "v1", "archive_capacity_bytes": 5000, "ram_capacity_bytes": 2000},
        "artifacts": [],
        "ram_allocations": [{"name": "buf", "size_bytes": 500, "start": 0, "end": 1}],
        "packaging_overhead_bytes": 0,
        "runtime_overhead_bytes": None,
    }
    acc_unknown = account_candidate_package(pkg_unknown)
    assert acc_unknown["ram_capacity_status"] == "unknown"
    assert acc_unknown["fit_status"] == "unknown"

    diff = diff_candidate_packages(pkg_zero, pkg_unknown)
    assert diff["diff"]["delta_runtime_overhead_bytes"] is None
    assert diff["diff"]["runtime_overhead_propagated_unknown"] is True


# ==============================================================================
# 4. Exclusions disclosure
# ==============================================================================


def test_exclusions_are_fully_disclosed_and_omitted_from_archive_totals():
    """Verify that excluded artifacts do not count toward archive bytes but are reported with reason."""
    pkg = {
        "name": "pkg_with_exclusions",
        "profile": {"version": "v1"},
        "artifacts": [
            {"name": "app", "size_bytes": 5000, "storage": "archive", "category": "code"},
            {"name": "test_harness", "size_bytes": 12000, "storage": "excluded", "category": "other", "exclusion_reason": "host test runner"},
            {"name": "gold_data", "size_bytes": 45000, "excluded": True, "category": "other", "exclusion_reason": "training golden vectors"},
        ],
        "packaging_overhead_bytes": 10,
        "runtime_overhead_bytes": 0,
    }
    acc = account_candidate_package(pkg)
    assert acc["total_serialized_bytes"] == 5000  # Excluded items NOT counted
    assert acc["excluded_bytes_total"] == 12000 + 45000 == 57000
    assert len(acc["excluded_artifacts"]) == 2

    reasons = {ex["name"]: ex["reason"] for ex in acc["excluded_artifacts"]}
    assert reasons["test_harness"] == "host test runner"
    assert reasons["gold_data"] == "training golden vectors"


# ==============================================================================
# 5. Adversarial and negative test cases
# ==============================================================================


def test_oversized_appvar_rejected():
    """AppVar exceeding MAXIMUM_APPVAR_PAYLOAD_BYTES (65,512) is rejected."""
    bad_pkg = {
        "name": "oversized_appvar",
        "profile": {"version": "v1"},
        "artifacts": [
            {"name": "giant_av", "size_bytes": 65513, "storage": "archive", "appvar": True},
        ],
        "packaging_overhead_bytes": 0,
        "runtime_overhead_bytes": 0,
    }
    with pytest.raises(ValueError, match="exceeds maximum 65512"):
        account_candidate_package(bad_pkg)


def test_negative_values_and_bad_types_rejected():
    """Negative sizes, alignments < 1, and negative overheads are rejected with clear errors."""
    with pytest.raises(ValueError, match="non-negative integer"):
        account_candidate_package({"name": "bad", "profile": {"version": "v1"}, "artifacts": [{"name": "a", "size_bytes": -5}]})

    with pytest.raises(ValueError, match="alignment_bytes"):
        account_candidate_package({"name": "bad", "profile": {"version": "v1"}, "artifacts": [{"name": "a", "size_bytes": 10, "alignment_bytes": 0}]})

    with pytest.raises(ValueError, match="packaging_overhead_bytes"):
        account_candidate_package({"name": "bad", "profile": {"version": "v1"}, "artifacts": [], "packaging_overhead_bytes": -1})

    with pytest.raises(ValueError, match="runtime_overhead_bytes"):
        account_candidate_package({"name": "bad", "profile": {"version": "v1"}, "artifacts": [], "runtime_overhead_bytes": -10})

    with pytest.raises(ValueError, match="unsupported category"):
        account_candidate_package({"name": "bad", "profile": {"version": "v1"}, "artifacts": [{"name": "a", "size_bytes": 10, "category": "magic_spell"}]})


def test_duplicate_artifact_names_rejected():
    """Candidate with duplicate artifact names is rejected."""
    bad_pkg = {
        "name": "duplicate_names",
        "profile": {"version": "v1"},
        "artifacts": [
            {"name": "duplicate", "size_bytes": 10, "category": "code"},
            {"name": "duplicate", "size_bytes": 20, "category": "code"},
        ],
    }
    with pytest.raises(ValueError, match="artifact names must be unique"):
        account_candidate_package(bad_pkg)


def test_invalid_ram_lifetime_interval_rejected():
    """RAM interval where end <= start is rejected."""
    bad_ram = {
        "name": "bad_ram",
        "profile": {"version": "v1"},
        "artifacts": [],
        "ram_allocations": [{"name": "bad_interval", "size_bytes": 100, "start": 5, "end": 5}],
    }
    with pytest.raises(ValueError, match="invalid RAM lifetime"):
        account_candidate_package(bad_ram)


def test_missing_host_file_raises_filenotfound():
    """Pointing to a non-existent host path raises FileNotFoundError."""
    bad_file = {
        "name": "missing_path",
        "profile": {"version": "v1"},
        "artifacts": [{"name": "ghost", "path": "/nonexistent/ghost_artifact.bin"}],
    }
    with pytest.raises(FileNotFoundError):
        account_candidate_package(bad_file)


# ==============================================================================
# 6. Sector fit simulation independent check
# ==============================================================================


def test_simulate_sector_packing_edge_cases():
    """Verify simulate_sector_packing handles empty, exact fit, and sector boundary rollover."""
    assert USABLE_SECTORS_IN_CEMU_STANDIN_ROM == 42
    assert SECTOR_BYTES == 65536

    # Empty set
    res_empty = simulate_sector_packing([])
    assert res_empty["sectors_used"] == 0
    assert res_empty["total_allocated_flash_bytes"] == 0
    assert res_empty["sector_slack_bytes"] == 0
    assert res_empty["fits_standin_rom"] is True

    # Exact sector fill (65,536)
    res_exact = simulate_sector_packing([SECTOR_BYTES])
    assert res_exact["sectors_used"] == 1
    assert res_exact["sector_slack_bytes"] == 0

    # Rollover: 65,000 + 1,000 > 65,536 -> requires 2 sectors
    res_roll = simulate_sector_packing([65000, 1000])
    assert res_roll["sectors_used"] == 2
    assert res_roll["total_allocated_flash_bytes"] == 2 * SECTOR_BYTES
    # Sector 1 has 536 slack; sector 2 has 64536 slack. Total slack = 65072
    assert res_roll["sector_slack_bytes"] == (2 * SECTOR_BYTES) - 66000 == 65072


def test_dataclass_input_objects_and_render_text():
    """Verify account_candidate_package and diff_candidate_packages accept Artifact and RamAllocation dataclasses."""
    base = {
        "name": "base",
        "profile": {"version": "v1"},
        "artifacts": [
            Artifact(name="code_bin", size_bytes=1000, category="code", storage="archive"),
        ],
        "ram_allocations": [
            RamAllocation(name="state", size_bytes=200, start=0, end=1),
        ],
        "packaging_overhead_bytes": 10,
        "runtime_overhead_bytes": 0,
    }
    cand = {
        "name": "cand",
        "profile": {"version": "v1"},
        "artifacts": [
            Artifact(name="code_bin", size_bytes=1100, category="code", storage="archive"),
        ],
        "ram_allocations": [
            RamAllocation(name="state", size_bytes=200, start=0, end=1),
        ],
        "packaging_overhead_bytes": 10,
        "runtime_overhead_bytes": 0,
    }
    diff = diff_candidate_packages(base, cand)
    rendered = render_text_diff(diff)
    assert "FLASH / ARCHIVE SIZE DIFF" in rendered
    assert "code_bin" in rendered


# ==============================================================================
# 7. CLI and text renderer test
# ==============================================================================


def test_cli_diff_execution_json_and_text(tmp_path: Path, capsys: pytest.CaptureFixture):
    """Test CLI invoking flash_size_diff in JSON and text format."""
    base_file = tmp_path / "base.json"
    cand_file = tmp_path / "cand.json"
    out_json = tmp_path / "out.json"

    base_file.write_text(json.dumps({
        "name": "base",
        "profile": {"version": "v1", "archive_capacity_bytes": 100000},
        "artifacts": [{"name": "app", "size_bytes": 2000, "category": "code", "storage": "archive"}],
        "packaging_overhead_bytes": 50,
        "runtime_overhead_bytes": 0,
    }), encoding="utf-8")

    cand_file.write_text(json.dumps({
        "name": "cand",
        "profile": {"version": "v1", "archive_capacity_bytes": 100000},
        "artifacts": [{"name": "app", "size_bytes": 2500, "category": "code", "storage": "archive"}],
        "packaging_overhead_bytes": 60,
        "runtime_overhead_bytes": 0,
    }), encoding="utf-8")

    # Run JSON CLI
    exit_code = main(["--baseline", str(base_file), "--candidate", str(cand_file), "--output", str(out_json)])
    assert exit_code == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["schema_version"] == "ffn_flash_size_diff_v1"
    assert saved["diff"]["delta_total_serialized_bytes"] == 500

    # Run Text CLI
    exit_text = main(["--baseline", str(base_file), "--candidate", str(cand_file), "--format", "text"])
    assert exit_text == 0
    captured = capsys.readouterr()
    assert "FLASH / ARCHIVE SIZE DIFF" in captured.out
    assert "code" in captured.out

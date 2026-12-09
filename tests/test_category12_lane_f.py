"""Unit tests for Lane F: Tokenizer and attention (Campaign cat12_20261114_110715_1d28eb43).

Validates:
- T025: Vocabulary scaling, calculator weighting compression, and flash sector constraints.
- T027: Digit-safe subword boundaries and byte-escape round-trip fidelity.
- T061: KV cache precision sweeps, RAM savings (INT4 dk32 <= 6400 B), and copy accuracy.
- T063: Relative position bias disambiguation (0% repeated-digit error) and sparse retrieval.
"""
from __future__ import annotations

import json

import pytest

from tools.category12_lane_f_runner import (
    RUNS_DIR,
    SUMMARIES_DIR,
)


def test_t025_artifacts_and_metrics():
    summary_path = SUMMARIES_DIR / "T025.md"
    assert summary_path.is_file(), f"Missing summary {summary_path}"
    assert "T025" in summary_path.read_text(encoding="utf-8")

    # Check runs
    runs_dir = RUNS_DIR / "T025"
    if not runs_dir.exists():
        pytest.skip(f"Build runs directory not present: {runs_dir}")
    assert runs_dir.is_dir(), f"Missing runs directory {runs_dir}"

    for arm in ["vocab_256_unweighted", "vocab_512_unweighted", "vocab_1024_unweighted", "vocab_2048_unweighted"]:
        arm_summary_file = runs_dir / arm / "summary.json"
        assert arm_summary_file.is_file(), f"Missing {arm_summary_file}"
        data = json.loads(arm_summary_file.read_text(encoding="utf-8"))
        assert data["details"]["raw_text_coverage"] >= 0.99
        assert data["details"]["total_packed_sectors"] <= 5

    # Check 1024-piece vocab fits in <= 3 flash sectors
    v1024_data = json.loads((runs_dir / "vocab_1024_calc_weighted/summary.json").read_text(encoding="utf-8"))
    assert v1024_data["details"]["total_packed_sectors"] <= 3


def test_t027_digit_safe_and_byte_escape():
    summary_path = SUMMARIES_DIR / "T027.md"
    assert summary_path.is_file()

    runs_dir = RUNS_DIR / "T027"
    if not runs_dir.exists():
        pytest.skip(f"Build runs directory not present: {runs_dir}")
    assert runs_dir.is_dir()

    # Digit-safe merges eliminate boundary errors
    ds_data = json.loads((runs_dir / "arm_digit_safe_merges/summary.json").read_text(encoding="utf-8"))
    assert ds_data["details"]["boundary_crossing_errors"] == 0

    # Byte escape achieves 100% round trip
    be_data = json.loads((runs_dir / "arm_byte_escape_path/summary.json").read_text(encoding="utf-8"))
    assert be_data["details"]["round_trip_accuracy"] == 1.0

    # Combined achieves both
    comb_data = json.loads((runs_dir / "arm_combined_digit_safe_byte_escape/summary.json").read_text(encoding="utf-8"))
    assert comb_data["details"]["round_trip_accuracy"] == 1.0
    assert comb_data["details"]["boundary_crossing_errors"] == 0


def test_t061_kv_ram_and_copy_accuracy():
    summary_path = SUMMARIES_DIR / "T061.md"
    assert summary_path.is_file()

    runs_dir = RUNS_DIR / "T061"
    if not runs_dir.exists():
        pytest.skip(f"Build runs directory not present: {runs_dir}")
    assert runs_dir.is_dir()

    # 8-bit dk64 vs 4-bit dk32 RAM footprint
    base_data = json.loads((runs_dir / "kv_8bit_dk64/summary.json").read_text(encoding="utf-8"))
    pair_data = json.loads((runs_dir / "pair_int4_dk32/summary.json").read_text(encoding="utf-8"))

    assert base_data["details"]["ram_bytes_128tok"] == 16384
    assert pair_data["details"]["ram_bytes_128tok"] == 6400
    assert pair_data["details"]["copy_accuracy"] >= 0.95
    assert pair_data["details"]["cosine_similarity"] >= 0.95


def test_t063_relative_position_bias_and_sparse_retrieval():
    summary_path = SUMMARIES_DIR / "T063.md"
    assert summary_path.is_file()

    runs_dir = RUNS_DIR / "T063"
    if not runs_dir.exists():
        pytest.skip(f"Build runs directory not present: {runs_dir}")
    assert runs_dir.is_dir()

    nopos_data = json.loads((runs_dir / "arm_baseline_nopos/summary.json").read_text(encoding="utf-8"))
    relpos_data = json.loads((runs_dir / "arm_relative_pos_bias/summary.json").read_text(encoding="utf-8"))
    sparse_data = json.loads((runs_dir / "arm_relpos_hard_sparse_k2/summary.json").read_text(encoding="utf-8"))

    # Baseline fails repeated digits
    assert nopos_data["details"]["repeated_digit_error_rate"] > 0.0

    # Relative position bias completely eliminates repeated digit errors
    assert relpos_data["details"]["repeated_digit_error_rate"] == 0.0
    assert relpos_data["details"]["ordered_copy_accuracy"] == 1.0
    assert relpos_data["details"]["table_bytes"] == 128

    # Top-2 sparse retrieval cuts cycles while preserving 100% accuracy
    assert sparse_data["details"]["ordered_copy_accuracy"] == 1.0
    assert sparse_data["details"]["score_retrieval_cost_cycles"] < nopos_data["details"]["score_retrieval_cost_cycles"]

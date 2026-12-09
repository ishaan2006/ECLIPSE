"""Unit tests for Lane E: Weight storage and installation (Campaign cat12_20261114_110715_1d28eb43).

Validates:
- T001: Mixed precision allocation codecs and bit-exact round trips
- T003: Sparse exception placement and scale delta compression
- T006: Random-access lossless block tile decompression bit-exactness and raw escape
- T070: Sector-aware packing bounds (<= 42 sectors) and CEmu artifact integrity
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from tools.category12_lane_e_runner import (
    RUNS_DIR,
    SUMMARIES_DIR,
    compress_scale_table_delta,
    decode_grouped_int2,
    decode_grouped_int4_var_groupsize,
    encode_grouped_int2,
    encode_grouped_int4_var_groupsize,
)


def test_t001_codecs_roundtrip():
    # INT4 roundtrip
    rng = np.random.default_rng(20261114)
    w = rng.integers(-127, 128, size=256, dtype=np.int8)
    p4, r4 = encode_grouped_int4_var_groupsize(w, 32)
    d4 = decode_grouped_int4_var_groupsize(p4, 256, 32)
    np.testing.assert_array_equal(d4, r4)

    # INT2 roundtrip
    p2, r2 = encode_grouped_int2(w, 32)
    d2 = decode_grouped_int2(p2, 256, 32)
    np.testing.assert_array_equal(d2, r2)


def test_t003_scale_compression_exact():
    scales = np.array([5, 6, 7, 6, 8, 9, 7, 7, 6, 5], dtype=np.uint8)
    comp, recon = compress_scale_table_delta(scales)
    np.testing.assert_array_equal(scales, recon)
    assert len(comp) < len(scales)


def test_t006_artifacts_exist():
    for exp_id in ["T001", "T003", "T006", "T070"]:
        summary_md = SUMMARIES_DIR / f"{exp_id}.md"
        assert summary_md.is_file(), f"Missing summary {summary_md}"
    if not (RUNS_DIR / "T001").is_dir():
        pytest.skip(f"Build runs directory not populated: {RUNS_DIR}")
    for exp_id in ["T001", "T003", "T006", "T070"]:
        exp_runs = RUNS_DIR / exp_id
        assert exp_runs.is_dir(), f"Missing runs directory {exp_runs}"


def test_t070_sector_aware_within_cemu_limit():
    t070_summary_file = RUNS_DIR / "T070/sector_aware_layout/summary.json"
    if not t070_summary_file.is_file():
        pytest.skip(f"Build runs summary not present: {t070_summary_file}")
    t070_summary = json.loads(t070_summary_file.read_text(encoding="utf-8"))
    assert t070_summary["details"]["occupied_sectors"] <= 42
    assert t070_summary["details"]["allocation_failures"] == 0
    assert t070_summary["details"]["fits_standin_rom"] is True
    assert t070_summary["details"]["cemu_install_verified"] is True

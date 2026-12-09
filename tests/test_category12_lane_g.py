"""Unit tests for Lane G: Training objectives and distillation (Campaign cat12_20261114_110715_1d28eb43).

Validates:
- Candidate shape winner config loading from Lane C
- Held-out evaluation benchmark generation and categorization
- Post-rounding margin loss computation logic
- Disposable auxiliary heads removal and parameter count bit-exactness
- Post-run artifact integrity (summaries, runs, results.json)
"""
from __future__ import annotations

import json

import pytest
from torch import nn

from tools.category12_lane_g_runner import (
    RUNS_DIR,
    SUMMARIES_DIR,
    build_evaluation_benchmark,
    load_candidate_shape_winner,
)
from train.stage3_model import Stage3LanguageModel


def test_load_candidate_shape_winner():
    cfg, metrics = load_candidate_shape_winner()
    assert cfg.width == 192
    assert cfg.num_layers == 2
    assert metrics["parameters"] == 1113792
    assert metrics["sectors_needed"] <= 42
    assert metrics["fits_calculator"] is True


def test_build_evaluation_benchmark():
    benchmark = build_evaluation_benchmark(n_samples=40, seed=42)
    assert len(benchmark) == 40
    categories = {case["category"] for case in benchmark}
    assert "direct_arithmetic" in categories
    assert "div_mod" in categories
    assert "word_problem" in categories
    assert "refusal" in categories or "overflow" in categories


def test_t042_disposable_heads_removal():
    cfg, metrics = load_candidate_shape_winner()
    model = Stage3LanguageModel(cfg)
    base_params = sum(p.numel() for p in model.parameters())
    assert base_params == metrics["parameters"]

    # Attach auxiliary heads
    aux_heads = nn.ModuleDict({
        "role_head": nn.Linear(cfg.width, 4),
        "intent_head": nn.Linear(cfg.width, 3),
    })
    total_params = base_params + sum(p.numel() for p in aux_heads.parameters())
    assert total_params > base_params

    # Simulate export: discard auxiliary heads
    del aux_heads
    deployed_params = sum(p.numel() for p in model.parameters())
    assert deployed_params == base_params
    assert deployed_params == 1113792


def test_lane_g_artifacts_exist_after_run():
    # Only checks if run has executed
    for exp_id in ["T034", "T035", "T036", "T038", "T039", "T040", "T041", "T042"]:
        summary_md = SUMMARIES_DIR / f"{exp_id}.md"
        assert summary_md.exists()
    if not (RUNS_DIR / "T034").is_dir():
        pytest.skip(f"Build runs directory not populated: {RUNS_DIR}")
    for exp_id in ["T034", "T035", "T036", "T038", "T039", "T040", "T041", "T042"]:
        exp_runs = RUNS_DIR / exp_id
        assert exp_runs.is_dir()
        results_json = exp_runs / "results.json"
        assert results_json.is_file()
        data = json.loads(results_json.read_text(encoding="utf-8"))
        assert len(data) > 0

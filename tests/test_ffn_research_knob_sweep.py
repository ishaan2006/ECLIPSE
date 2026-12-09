import builtins

import pytest

from tools.ffn_observatory.research.knob_sweep import (
    RANKING_RULE,
    freeze_grid,
    load_rows,
    run_sweep,
    validate_frozen_grid,
)


def make_grid():
    return {
        "schema": "r28-knob-grid-v1",
        "split": "selection",
        "seeds": [7, 11],
        "candidates": [
            {"candidate_id": "baseline", "is_baseline": True, "knobs": {}},
            {"candidate_id": "candidate-a", "knobs": {"sampling_temperature": 0.8}},
        ],
        "ranking_rule": RANKING_RULE,
    }


def test_grid_requires_baseline_and_rejects_unknown_knobs():
    spec = make_grid()
    spec["candidates"].pop(0)
    with pytest.raises(ValueError, match="baseline"):
        freeze_grid(spec)
    spec = make_grid()
    spec["candidates"][1]["knobs"] = {"decoding_top_k": 3}
    with pytest.raises(ValueError, match="unsupported"):
        freeze_grid(spec)


def test_frozen_grid_mutation_is_refused():
    frozen = freeze_grid(make_grid())
    frozen.spec["candidates"][1]["knobs"]["sampling_temperature"] = 1.0
    with pytest.raises(ValueError, match="changed after freeze"):
        validate_frozen_grid(frozen)


def test_protected_path_is_refused_before_open(monkeypatch, tmp_path):
    path = tmp_path / "final_eval.jsonl"

    def forbidden_open(*args, **kwargs):
        raise AssertionError("protected path reached open")

    monkeypatch.setattr(builtins, "open", forbidden_open)
    monkeypatch.setattr(type(path), "open", forbidden_open)
    with pytest.raises(PermissionError, match="before open"):
        load_rows(path, split="selection")


def test_baseline_included_and_ties_prefer_baseline():
    frozen = freeze_grid(make_grid())
    result = run_sweep(frozen, [{"row_id": "synthetic-1"}], lambda row, knobs, seed: 0.5)
    assert result["winner_candidate_id"] == "baseline"
    assert len(result["candidates"]) == 2
    baseline = next(record for record in result["candidates"] if record["is_baseline"])
    assert {record["seed"] for record in baseline["scores"]} == {7, 11}
    assert all("elapsed_seconds" in record for record in baseline["scores"])


def test_missing_score_is_not_zero_or_success():
    frozen = freeze_grid(make_grid())
    with pytest.raises(ValueError, match="non-finite"):
        run_sweep(frozen, [{"row_id": "synthetic-1"}], lambda row, knobs, seed: float("nan"))

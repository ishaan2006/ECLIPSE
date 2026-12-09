"""Synthetic persisted-run coverage for checkpoint comparisons."""

import json
import sqlite3

import pytest

from tools.ffn_observatory.compare import ComparisonSpec, compare_runs


def _make_run(path, run_id, *, adapter=None, epsilon=0.0, scope="teacher_forced_corpus", stage="stage3", banks=None, corpus="same"):
    path.mkdir()
    manifest = {
        "run_id": run_id,
        "adapter": adapter or {"adapter_id": "stage3-sequence", "version": 1, "semantics": "relu2-topk-quantized"},
        "stage": stage,
        "scope": scope,
        "provenance": {"corpus_sha256": corpus, "tokenizer_sha256": "tok"},
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    db = sqlite3.connect(path / "stats.sqlite")
    db.executescript("""
      CREATE TABLE runs(run_id TEXT, epsilon REAL, metadata_json TEXT);
      CREATE TABLE banks(bank_identifier TEXT, layer_index INTEGER, bank_kind TEXT, expert_index INTEGER,
                         neuron_count INTEGER, bank_opportunities INTEGER, stage_capabilities_json TEXT, quantization_json TEXT);
      CREATE TABLE layer_stats(layer_index INTEGER, opportunities INTEGER);
      CREATE TABLE neuron_stats(bank_identifier TEXT, neuron_index INTEGER, finite_count INTEGER, nonfinite_count INTEGER,
        activation_count INTEGER, positive_count INTEGER, negative_count INTEGER, zero_count INTEGER, sum_abs REAL,
        active_sum REAL, active_abs_sum REAL, mean REAL, m2 REAL, minimum REAL, maximum REAL);
    """)
    db.execute("INSERT INTO runs VALUES (?, ?, '{}')", (run_id, epsilon))
    for identifier, row in (banks or {"layer:0/routed:0": ("routed", 0, 2, 2, [1, 0])}).items():
        kind, expert, width, opportunities, counts = row
        db.execute("INSERT INTO banks VALUES (?,0,?,?,?, ?,NULL,NULL)", (identifier, kind, expert, width, opportunities))
        db.execute("INSERT INTO layer_stats VALUES (0, 10)")
        for index, count in enumerate(counts):
            db.execute("INSERT INTO neuron_stats VALUES (?, ?, 10,0,?, ?,0,?, ?, ?, ?, ?,0,?,?)",
                       (identifier, index, count, count, 10-count, float(count), float(count), float(count), float(count), float(count), 0.0))
    db.commit()
    db.close()
    return path


def test_exact_aligned_pair_deltas_and_separate_denominators(tmp_path):
    left = _make_run(tmp_path / "a", "a")
    right = _make_run(tmp_path / "b", "b", banks={"layer:0/routed:0": ("routed", 0, 2, 4, [2, 0])})
    result = compare_runs(left, right)
    assert result["compatibility"]["compatible"]
    bank = result["banks"][0]
    assert (bank["left_opportunities"], bank["right_opportunities"]) == (2, 4)
    first = bank["neurons"][0]
    assert first["left"]["conditional_rate"] == 0.5
    assert first["right"]["conditional_rate"] == 0.5
    assert first["deltas"] == {"activation_count": 1, "conditional_rate": 0.0, "global_rate": 0.1, "mean": 1.0}
    assert bank["neurons"][1]["deltas"]["activation_count"] == 0


@pytest.mark.parametrize(("field", "value", "mismatch"), [
    ("epsilon", 0.25, "epsilon"),
    ("scope", "execution", "scope"),
    ("stage", "integer", "stage"),
    ("adapter", {"adapter_id": "other", "version": 1}, "adapter"),
])
def test_semantic_mismatch_disables_paired_deltas(tmp_path, field, value, mismatch):
    left = _make_run(tmp_path / "a", "a")
    args = {field: value}
    right = _make_run(tmp_path / "b", "b", **args)
    result = compare_runs(left, right)
    assert result["compatibility"]["semantic_mismatches"] == [mismatch]
    assert not result["banks"][0]["neurons"][0]["paired"]
    assert result["banks"][0]["neurons"][0]["deltas"] == {}


def test_routing_and_topology_mismatch_keep_side_values_without_zero_delta(tmp_path):
    left = _make_run(tmp_path / "a", "a")
    right = _make_run(tmp_path / "b", "b", banks={"layer:0/routed:0": ("routed", 0, 2, 0, [0, 0])})
    bank = compare_runs(left, right)["banks"][0]
    assert bank["routing_changed"]
    assert bank["neurons"][0]["left"] is not None and bank["neurons"][0]["right"] is not None
    assert not bank["neurons"][0]["paired"]
    assert bank["neurons"][0]["deltas"] == {}

    other = _make_run(tmp_path / "c", "c", banks={"layer:0/routed:0": ("routed", 0, 1, 2, [1])})
    result = compare_runs(left, other)
    assert not result["compatibility"]["topology_matches"]
    assert "layer:0/routed:0" in result["compatibility"]["mismatched_banks"]


def test_missing_banks_and_corpus_differences_are_reported_and_output_is_deterministic(tmp_path):
    left = _make_run(tmp_path / "a", "a")
    right = _make_run(tmp_path / "b", "b", banks={"layer:1/anchor": ("anchor", None, 1, 2, [0])}, corpus="other")
    one = compare_runs(left, right)
    two = compare_runs(left, right)
    assert one == two
    assert not one["controlled_comparison"]
    assert one["compatibility"]["missing_left_banks"] == ["layer:1/anchor"]
    assert one["compatibility"]["missing_right_banks"] == ["layer:0/routed:0"]
    assert all(not bank["compatible"] for bank in one["banks"])


def test_identical_checkpoint_zero_integer_delta(tmp_path):
    """Comparing runs from an identical checkpoint yields exact zero integer count deltas and zero rates."""
    left = _make_run(tmp_path / "a", "a")
    right = _make_run(tmp_path / "b", "b")
    result = compare_runs(left, right)
    assert result["compatibility"]["compatible"]
    assert result["controlled_comparison"]
    bank = result["banks"][0]
    for neuron in bank["neurons"]:
        assert neuron["paired"]
        # Integer delta must be exact integer 0
        assert neuron["deltas"]["activation_count"] == 0
        assert isinstance(neuron["deltas"]["activation_count"], int)
        assert neuron["deltas"]["conditional_rate"] == 0.0
        assert neuron["deltas"]["global_rate"] == 0.0
        assert neuron["deltas"]["mean"] == 0.0


def test_corpus_only_mismatch_unconfounded_with_banks(tmp_path):
    """Corpus mismatch with identical banks flags controlled_comparison=False without topology errors."""
    left = _make_run(tmp_path / "a", "a", corpus="corpus_A")
    right = _make_run(tmp_path / "b", "b", corpus="corpus_B")
    result = compare_runs(left, right)
    # Banks and topology are completely matched and compatible
    assert result["compatibility"]["compatible"]
    assert result["compatibility"]["topology_matches"]
    assert result["compatibility"]["missing_left_banks"] == []
    assert result["compatibility"]["missing_right_banks"] == []
    assert result["compatibility"]["mismatched_banks"] == []
    assert result["banks"][0]["compatible"]
    assert result["banks"][0]["neurons"][0]["paired"]
    # Controlled comparison must be False specifically because corpus differs
    assert not result["controlled_comparison"]


def test_spec_is_immutable_and_checked_against_sources(tmp_path):
    spec = ComparisonSpec(("a", "b"))
    with pytest.raises((AttributeError, TypeError)):
        spec.alignment_mode = "semantic"  # type: ignore[misc]
    with pytest.raises(ValueError, match="source_run_ids"):
        compare_runs(_make_run(tmp_path / "a", "a"), _make_run(tmp_path / "b", "b"), spec=ComparisonSpec(("b", "a")))

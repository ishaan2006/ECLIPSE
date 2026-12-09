"""Tests for deterministic aligned prompt token comparison."""

from dataclasses import FrozenInstanceError

import pytest

from tools.ffn_observatory.prompt_alignment import (
    TokenObservation,
    align_prompt_tokens,
    compare_manual_spans,
    evaluate_comparison_compatibility,
    validate_correctness_label,
)


def _tokens(ids, *, experts=None, values=None):
    experts = experts or [0] * len(ids)
    values = values or list(range(len(ids)))
    return [TokenObservation(token, {"activation": value}, expert=expert) for token, expert, value in zip(ids, experts, values)]


def _align(left, right, **kwargs):
    return align_prompt_tokens(left, right, left_tokenizer_fingerprint="same", right_tokenizer_fingerprint="same", **kwargs)


def test_inserted_token_is_a_gap_and_alignment_is_deterministic():
    left, right = _tokens([10, 20, 30]), _tokens([10, 99, 20, 30])
    first = _align(left, right)
    assert first == _align(left, right)
    assert [(p.left_index, p.right_index) for p in first.aligned_pairs] == [(0, 0), (None, 1), (1, 2), (2, 3)]
    assert first.aligned_pairs[1].left_values is None
    assert first.aligned_pairs[1].value_deltas == {}
    with pytest.raises(FrozenInstanceError):
        first.enabled = False  # type: ignore[misc]


def test_repeated_tokens_use_stable_left_consuming_tie_rule():
    result = _align(_tokens([1, 1, 2]), _tokens([1, 2, 1]))
    assert [(p.left_index, p.right_index) for p in result.aligned_pairs] == [(0, 0), (1, None), (2, 1), (None, 2)]
    assert _align(_tokens([1, 1, 2]), _tokens([1, 2, 1])) == result


def test_tokenizer_mismatch_disables_alignment_with_reason():
    result = align_prompt_tokens(_tokens([1]), _tokens([1]), left_tokenizer_fingerprint="a", right_tokenizer_fingerprint="b")
    assert not result.enabled
    assert result.aligned_pairs == ()
    assert "tokenizer fingerprints differ" in result.reason


def test_routing_change_keeps_per_side_values_and_suppresses_delta():
    left = _tokens([1, 2], experts=[0, 1], values=[3, 7])
    right = _tokens([1, 2], experts=[0, 2], values=[5, 11])
    result = _align(left, right)
    assert result.aligned_pairs[0].value_deltas == {"activation": 2}
    changed = result.aligned_pairs[1]
    assert changed.routing_changed
    assert changed.left_values == {"activation": 7}
    assert changed.right_values == {"activation": 11}
    assert changed.value_deltas == {}
    assert result.routing_changes == (1,)
    assert result.value_deltas == ({"activation": 2}, {})


def test_uneligible_side_does_not_emit_metric_delta():
    left = [TokenObservation(1, {"activation": 2}, expert=0, eligible=False)]
    right = _tokens([1], values=[5])
    assert _align(left, right).aligned_pairs[0].value_deltas == {}


def test_length_guard_disables_automatic_alignment():
    result = _align(_tokens([1, 2]), _tokens([1]), max_alignment_length=1)
    assert not result.enabled
    assert "manual spans" in result.reason


def test_deterministic_token_alignment_with_insertions_and_repeats():
    """Named ledger test for deterministic alignment with insertions and repeated tokens."""
    # Insertions:
    left, right = _tokens([10, 20, 30]), _tokens([10, 99, 20, 30])
    res1 = _align(left, right)
    assert res1 == _align(left, right)
    assert [(p.left_index, p.right_index) for p in res1.aligned_pairs] == [(0, 0), (None, 1), (1, 2), (2, 3)]
    assert res1.aligned_pairs[1].token_id == 99
    assert res1.aligned_pairs[1].left_values is None
    assert res1.aligned_pairs[1].value_deltas == {}

    # Repeats with stable tie-break:
    res2 = _align(_tokens([1, 1, 2]), _tokens([1, 2, 1]))
    assert [(p.left_index, p.right_index) for p in res2.aligned_pairs] == [(0, 0), (1, None), (2, 1), (None, 2)]


def test_tokenizer_mismatch_and_routing_changes():
    """Named ledger test for tokenizer mismatch guard and routing change handling."""
    # Tokenizer mismatch disables automatic alignment
    mismatch = align_prompt_tokens(_tokens([1]), _tokens([1]), left_tokenizer_fingerprint="tok_a", right_tokenizer_fingerprint="tok_b")
    assert not mismatch.enabled
    assert mismatch.aligned_pairs == ()
    assert "tokenizer fingerprints differ" in mismatch.reason

    # Routing change keeps per-side values and suppresses delta
    left = _tokens([1, 2], experts=[0, 1], values=[10, 20])
    right = _tokens([1, 2], experts=[0, 3], values=[15, 30])
    res = _align(left, right)
    assert res.aligned_pairs[0].value_deltas == {"activation": 5}
    assert res.aligned_pairs[1].routing_changed is True
    assert res.aligned_pairs[1].left_values == {"activation": 20}
    assert res.aligned_pairs[1].right_values == {"activation": 30}
    assert res.aligned_pairs[1].value_deltas == {}


def test_compatibility_gate_blocks_direct_deltas_on_mismatch():
    """Compatibility gate checks adapter semantics, epsilon, stage, and scope."""
    left_meta = {"adapter_id": "stage3_sequence", "epsilon": 0.0, "stage": "post_mask", "scope": "valid"}
    right_meta = {"adapter_id": "stage3_sequence", "epsilon": 0.01, "stage": "post_mask", "scope": "valid"}
    report = evaluate_comparison_compatibility(left_meta, right_meta)
    assert not report.compatible
    assert not report.allow_direct_deltas
    assert any("epsilon mismatch" in m for m in report.mismatches)

    # When applied to alignment, direct deltas are blocked
    left = _tokens([1], values=[10])
    right = _tokens([1], values=[15])
    aligned = align_prompt_tokens(left, right, left_tokenizer_fingerprint="same", right_tokenizer_fingerprint="same", compatibility=report)
    assert aligned.aligned_pairs[0].value_deltas == {}  # deltas suppressed due to compatibility gate


def test_manual_span_comparisons():
    """Manual spans allow pairing without tokenizer identity and label span mode."""
    left = _tokens([10, 20, 30], values=[1.0, 2.0, 3.0])
    right = _tokens([100, 200], values=[5.0, 6.0])
    result = compare_manual_spans(left, right, spans=[((0, 2), (0, 2))])
    assert result.enabled
    assert result.mode == "manual_span"
    assert len(result.aligned_pairs) == 2
    assert result.aligned_pairs[0].left_index == 0
    assert result.aligned_pairs[0].right_index == 0
    assert result.aligned_pairs[0].value_deltas == {"activation": 4.0}


def test_saved_evaluator_labels_require_provenance():
    """Correctness annotations cannot be inferred from text; require saved evaluator or annotation."""
    valid = validate_correctness_label("correct", source="saved_evaluator", evaluator_version="v1.2")
    assert valid.status == "correct"
    assert valid.source == "saved_evaluator"

    with pytest.raises(ValueError, match="must come from 'saved_evaluator' or 'explicit_annotation'"):
        validate_correctness_label("correct", source="inferred_from_text")

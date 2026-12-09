import numpy as np
import pytest

from tools.ffn_observatory.research.copy_inspector import inspect_copy_operator
from tools.ffn_observatory.research.mingru_inspector import inspect_mingru_recurrence


def test_copy_boost_uses_cumulative_binary_presence_and_matches_observed_delta():
    ids = np.array([2, 2, 1])
    gates = np.array([0.0, 0.0, 0.0])  # sigmoid = 1/2, multiplier = 2
    expected = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    result = inspect_copy_operator(
        gate_logits=gates,
        context_token_ids=ids,
        vocabulary_size=3,
        multiplier=2.0,
        observed_logits_with_copy=expected,
        observed_logits_without_copy=np.zeros_like(expected),
    )
    np.testing.assert_array_equal(result.context_presence, [[0, 0, 1], [0, 0, 1], [0, 1, 1]])
    np.testing.assert_array_equal(result.per_token_boost, expected)
    np.testing.assert_array_equal(result.observed_logit_delta, expected)
    assert result.status == "available"


def test_copy_absent_is_unavailable_and_zero_gate_is_real_zero():
    absent = inspect_copy_operator(
        gate_logits=None, context_token_ids=np.array([1]), vocabulary_size=2, multiplier=1.5
    )
    assert absent.status == "unavailable"
    assert absent.per_token_boost is None
    zero = inspect_copy_operator(
        gate_logits=np.array([0.0]), context_token_ids=np.array([1]), vocabulary_size=2, multiplier=0.0
    )
    assert zero.per_token_boost is not None
    assert zero.per_token_boost[0, 1] == 0.0


def test_copy_rejects_partial_observed_pair_and_bad_token():
    with pytest.raises(ValueError, match="both with-copy"):
        inspect_copy_operator(
            gate_logits=np.array([0.0]), context_token_ids=np.array([0]), vocabulary_size=1,
            multiplier=1.0, observed_logits_with_copy=np.zeros((1, 1))
        )
    with pytest.raises(ValueError, match="outside"):
        inspect_copy_operator(
            gate_logits=np.array([0.0]), context_token_ids=np.array([1]), vocabulary_size=1, multiplier=1.0
        )


def test_mingru_matches_independent_step_loop_and_quantization_drift():
    gate = np.array([[0.5], [0.25], [0.5]])
    candidate = np.array([[1.0], [0.0], [-1.0]])
    # Independent scalar loop: q(x)=round(x*2)/2, bounded to [-1, 0.5].
    state = 0.0
    pre, post = [], []
    for g, c in zip(gate[:, 0], candidate[:, 0], strict=True):
        updated = g * c + (1.0 - g) * state
        pre.append(updated)
        state = min(max(np.rint(updated * 2.0), -2), 1) / 2.0
        post.append(state)
    result = inspect_mingru_recurrence(
        gate, candidate, quantization_scale=0.5, code_minimum=-2, code_maximum=1,
        selected_spans=((0, 3),), selected_dimensions=(0,)
    )
    np.testing.assert_array_equal(result.state_before_quantization[:, 0], pre)
    np.testing.assert_array_equal(result.state_after_quantization[:, 0], post)
    np.testing.assert_array_equal(result.quantization_drift[:, 0], np.array(post) - np.array(pre))
    assert result.selected_spans == ((0, 3),)


def test_mingru_reset_keeps_same_digit_positions_distinct_and_detects_bad_span_order():
    gate = np.array([[1.0], [0.0], [1.0]])
    candidate = np.array([[1.0], [0.0], [0.0]])
    result = inspect_mingru_recurrence(gate, candidate, selected_spans=((0, 1), (2, 3)))
    np.testing.assert_array_equal(result.state_after_quantization[:, 0], [1.0, 1.0, 0.0])
    assert result.state_after_quantization[1, 0] != result.state_after_quantization[2, 0]
    with pytest.raises(ValueError, match="ordered"):
        inspect_mingru_recurrence(gate, candidate, selected_spans=((2, 3), (0, 1)))


def test_mingru_missing_capture_is_not_zero_and_bad_gate_fails():
    with pytest.raises(ValueError, match="gate and candidate"):
        inspect_mingru_recurrence(np.array([[np.nan]]), np.zeros((1, 1)))
    empty = inspect_mingru_recurrence(np.zeros((0, 2)), np.zeros((0, 2)))
    assert empty.state_norm.shape == (0,)
    with pytest.raises(ValueError, match="gate values"):
        inspect_mingru_recurrence(np.array([[1.1]]), np.zeros((1, 1)))

"""R15 host-int synthetic fixtures with hand-calculated softmax expectations."""

from __future__ import annotations

import pytest
import torch

from tools.ffn_observatory.research.attention_knockout import (
    knockout_source_scores,
    temporary_source_score_mask,
)


def test_knockout_recomputes_survivor_softmax_and_zeroes_excluded_source() -> None:
    # Scores [ln(1), ln(2), ln(3)]; masking the middle leaves 1:3 => 1/4, 0, 3/4.
    scores = torch.tensor(
        [[[0.0, torch.log(torch.tensor(2.0, dtype=torch.float64)).item(), torch.log(torch.tensor(3.0, dtype=torch.float64)).item()]]],
        dtype=torch.float64,
    )
    result = knockout_source_scores(scores, torch.tensor([[[False, True, False]]]), layer_index=2, head_index=1, query_index=4)
    assert result.probabilities.tolist() == [[[0.25, 0.0, 0.75]]]
    assert result.probabilities.sum(dim=-1).tolist() == [[1.0]]
    assert not result.all_masked_rows.any()
    assert (result.layer_index, result.head_index, result.query_index) == (2, 1, 4)


def test_noop_is_bit_exact_and_input_is_unchanged() -> None:
    scores = torch.tensor([[0.25, -3.0, 2.0], [8.0, 8.0, 8.0]], dtype=torch.float64)
    original = scores.clone()
    result = knockout_source_scores(scores, torch.zeros_like(scores, dtype=torch.bool))
    assert torch.equal(result.probabilities, torch.softmax(original, dim=-1))
    assert torch.equal(scores, original)


def test_all_masked_requires_explicit_policy_and_zero_policy_is_finite_labeled() -> None:
    scores = torch.tensor([[1.0, 2.0], [4.0, 5.0]])
    masks = torch.tensor([[True, True], [False, True]])
    with pytest.raises(ValueError, match="masks every source"):
        knockout_source_scores(scores, masks)
    result = knockout_source_scores(scores, masks, all_masked_policy="zero_output")
    assert result.all_masked_policy == "zero_output"
    assert result.all_masked_rows.tolist() == [True, False]
    assert result.probabilities[0].tolist() == [0.0, 0.0]
    assert result.probabilities[1].tolist() == [1.0, 0.0]
    assert torch.isfinite(result.probabilities).all()


def test_zero_is_a_real_unmasked_source_and_bad_mask_is_rejected() -> None:
    # A real score of 0 survives and contributes exp(0)=1; masked scores become zero probability.
    result = knockout_source_scores(torch.tensor([0.0, 0.0]), torch.tensor([False, True]))
    assert result.probabilities.tolist() == [1.0, 0.0]
    with pytest.raises(ValueError, match="booleans"):
        knockout_source_scores(torch.tensor([0.0, 0.0]), torch.tensor([0, 1]))


def test_temporary_mask_restores_values_even_when_intervention_fails() -> None:
    scores = torch.tensor([[0.0, 1.0]])
    original = scores.clone()
    with pytest.raises(RuntimeError, match="downstream"), temporary_source_score_mask(
        scores, torch.tensor([[True, False]])
    ) as intervened:
        assert torch.isneginf(intervened[0, 0])
        raise RuntimeError("downstream")
    assert torch.equal(scores, original)


def test_bad_policy_and_nonfinite_input_fail_fast() -> None:
    with pytest.raises(ValueError, match="all_masked_policy"):
        knockout_source_scores(torch.tensor([1.0]), torch.tensor([False]), all_masked_policy="nan")
    with pytest.raises(ValueError, match="finite"):
        knockout_source_scores(torch.tensor([float("nan")]), torch.tensor([False]))

import pytest
import torch

from train.stage3_pointer_copy import DigitPointerHead, compute_inside_calc_mask_and_open_index

OPEN, CLOSE = 6, 7


def test_inside_mask_excludes_close_and_includes_open():
    ids = torch.tensor([[1, 20, OPEN, 21, 22, CLOSE, 23, OPEN, 24]])
    inside, open_index = compute_inside_calc_mask_and_open_index(ids)
    assert inside[0].tolist() == [False, False, True, True, True, False, False, True, True]
    assert open_index[0].tolist() == [-1, -1, 2, 2, 2, 2, 2, 7, 7]


def test_rejects_wrong_rank():
    with pytest.raises(ValueError):
        compute_inside_calc_mask_and_open_index(torch.tensor([1, 2, 3]))


def _digit_mask():
    mask = torch.zeros(32, dtype=torch.bool)
    mask[[10, 11, 12]] = True
    return mask


def test_control_head_boosts_only_prompt_digits_inside_calc():
    head = DigitPointerHead(8, _digit_mask(), uniform_scores=True)
    ids = torch.tensor([[1, 10, 11, 20, OPEN, 12, CLOSE, 21]])
    hidden = torch.zeros(1, 8, 8)
    base = torch.zeros(1, 8, 32)
    out = head(ids, hidden, base)
    # Position 4 is the `<calc>` input: sources are digits before it (10, 11); 12 is after it.
    assert out[0, 4, 10] > 0 and out[0, 4, 11] > 0 and out[0, 4, 12] == 0
    # Positions outside calc are bit-identical to the base logits.
    assert torch.equal(out[0, :4], base[0, :4])
    assert torch.equal(out[0, 6:], base[0, 6:])


def test_pointer_head_with_no_source_leaves_logits_unchanged():
    head = DigitPointerHead(8, _digit_mask())
    ids = torch.tensor([[1, 20, OPEN, 12, 13]])
    base = torch.randn(1, 5, 32)
    assert torch.equal(head(ids, torch.randn(1, 5, 8), base), base)


def test_pointer_mass_sums_to_gate_times_scale():
    torch.manual_seed(0)
    head = DigitPointerHead(8, _digit_mask())
    ids = torch.tensor([[10, 11, 12, 20, OPEN]])
    hidden = torch.randn(1, 5, 8)
    delta = head(ids, hidden, torch.zeros(1, 5, 32))[0, 4]
    expected = torch.sigmoid(head.gate_projection(hidden))[0, 4, 0] * torch.exp(head.log_boost_scale)
    assert delta.sum().item() == pytest.approx(expected.item(), rel=1e-5)
    # Source key j copies token j+1: sources are tokens 11 and 12 (key positions 0 and 1), plus 20? not digit.
    assert delta[10] == 0

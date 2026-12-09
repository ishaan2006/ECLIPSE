"""S3-T15 hand cases and float/QAT comparison checks."""
import numpy as np
import pytest
import torch

from reference.stage3_integer_ops import (
    attention_window,
    class_factored_head,
    copy_or_generate,
    min_gru_step,
    relu_squared_expert,
    router_top1,
    sample_token,
    top_k_mask,
    xorshift32_next,
)
from train.stage3_model import AttentionWindow, ClassFactoredHead, ExpertMLP, MinGRUStep


def test_min_gru_boundaries_and_tie_rounding():
    assert min_gru_step(-7, 9, 0) == -7
    assert min_gru_step(-7, 9, 255) == 9
    assert min_gru_step(-4, 4, 128) == 0
    float_value = MinGRUStep()(torch.tensor(-4.0), torch.tensor(4.0), torch.tensor(128 / 255)).item()
    assert abs(float_value - min_gru_step(-4, 4, 128)) <= 1.0


def test_attention_equal_scores_and_float_module_match():
    exp = [1] * 256
    integer = attention_window([0, 0], [[0, 0], [0, 0]], [[3, -2], [1, 4]], exp_table=exp)
    float_result = AttentionWindow()(torch.tensor([0.0, 0.0]), torch.zeros((2, 2)), torch.tensor([[3.0, -2.0], [1.0, 4.0]])).tolist()
    assert integer == [2, 1]
    assert np.allclose(float_result, integer, atol=1.0)
    with pytest.raises(ValueError, match="incompatible shapes"):
        attention_window([0], [], [], exp_table=exp)


def test_router_tie_selects_lowest_and_histogram_mask_is_stable():
    assert router_top1([5, 5, 4]) == 0
    assert top_k_mask([5] * 256, 32) == [1] * 32 + [0] * 224
    assert top_k_mask([9, 9, 7, 6], 2) == [1, 1, 0, 0]


def test_relu_squared_expert_and_float_module_with_quantized_weights():
    weights = [([[1, 0], [0, 1]], [[1, 0], [0, 1]])]
    integer = relu_squared_expert([8, 4], weights, [7], top_k=1)
    model = ExpertMLP(2, 2, 2, expert_count=1)
    with torch.no_grad():
        model.router.weight.zero_()
        model.up[0].weight.copy_(torch.eye(2)); model.up[0].bias.zero_()
        model.down[0].weight.copy_(torch.eye(2)); model.down[0].bias.zero_()
    float_output, selected, mask = model(torch.tensor([8.0, 4.0]))
    assert integer == [1, 0]
    assert selected.item() == 0 and mask.tolist() == [1.0, 1.0]
    assert torch.allclose(float_output, torch.tensor([1.0, 0.0]), atol=1.0)


def test_class_factored_head_layout_and_copy_choice():
    token_logits = [[row * 100 + column for column in range(32)] for row in range(32)]
    output = class_factored_head(list(range(32)), token_logits)
    assert len(output) == 1024
    assert output[0] == 0 and output[33] == 102
    float_head = ClassFactoredHead(4)
    assert float_head(torch.zeros(4)).shape == (1024,)
    assert copy_or_generate(copy_requested=True, prompt_tokens=[1, 2], generated_tokens=[8]) == ("copy", [1, 2])
    assert copy_or_generate(copy_requested=False, prompt_tokens=[1, 2], generated_tokens=[8]) == ("generate", [8])


def test_fixed_seed_integer_sampling_is_reproducible():
    expected = xorshift32_next(123456)[0]
    token1, seed1 = sample_token([0, 0, 0], seed=123456, exp_table=[1] * 256)
    token2, seed2 = sample_token([0, 0, 0], seed=123456, exp_table=[1] * 256)
    assert token1 == expected % 3 == token2
    assert seed1 == seed2 == expected

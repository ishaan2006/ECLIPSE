"""R11 logit lens checks on synthetic Stage 3-shaped models only."""

import pytest
import torch
from torch import nn

from tools.ffn_observatory.research import logit_lens as logit_lens_module
from tools.ffn_observatory.research.component_capture import (
    UnsupportedComponentSiteError,
    build_stage3_component_registry,
)
from tools.ffn_observatory.research.logit_lens import LogitLensError, logit_lens
from train.stage3_model import Stage3Config, Stage3LanguageModel


def tiny_model(*, copy=True):
    torch.manual_seed(19)
    config = Stage3Config(
        vocab_size=1024, width=32, num_layers=2, layer_types=("mingru", "mingru"), kv_dim=8,
        expert_hidden=16, expert_count=2, top_k_mask=4, shared_anchor_units=0,
        class_factored_head=True, use_copy_operator=copy, qat=False, max_seq_len=8,
    )
    return Stage3LanguageModel(config).eval()


def test_final_snapshot_matches_pre_copy_head_and_copy_effect_is_separate():
    model = tiny_model(copy=True)
    tokens = torch.tensor([[1, 5, 5, 9]])
    report = logit_lens(model, build_stage3_component_registry(model), tokens)
    assert report.snapshots[-1].is_final
    assert torch.equal(report.snapshots[-1].logits, report.pre_copy_logits)
    assert torch.equal(report.final_logits, model(tokens))
    assert report.max_abs_final_error > 0.0
    assert all("not an actual model prediction" in item.interpretation
               for item in report.snapshots[:-1])


def test_toy_hand_computed_head_projection():
    class ToyRegistry:
        architecture_id = "toy"
        head = type("Head", (), {
            "class_head": None, "token_head": None,
            "dense_head": nn.Linear(2, 3, bias=True),
        })()

    head = ToyRegistry.head.dense_head
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [1., 1.]]))
        head.bias.copy_(torch.tensor([0.5, -0.5, 1.]))
    values = torch.tensor([[[1., 2.]]])
    expected = torch.tensor([[[1.5, 1.5, 4.0]]])
    assert torch.equal(logit_lens_module._apply_declared_head(ToyRegistry, values), expected)


def test_unsupported_site_fails_closed_and_invalid_input_rejected():
    model = tiny_model()
    registry = build_stage3_component_registry(model)
    with pytest.raises(UnsupportedComponentSiteError, match="unknown component site"):
        registry.require("layer:999/ffn")
    with pytest.raises(LogitLensError, match="unsupported model type"):
        logit_lens(nn.Linear(2, 2), registry, torch.tensor([[1]]))
    with pytest.raises(ValueError, match="rank-2 integer"):
        logit_lens(model, registry, torch.ones((1, 2), dtype=torch.float32))


def test_no_copy_operator_has_zero_null_difference():
    model = tiny_model(copy=False)
    tokens = torch.tensor([[2, 3]])
    report = logit_lens(model, build_stage3_component_registry(model), tokens)
    assert report.max_abs_final_error == 0.0
    assert torch.equal(report.final_logits, report.pre_copy_logits)

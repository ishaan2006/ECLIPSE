"""R10 shared component capture: registry capability declarations, capture invariance, budgets, hook cleanup.

Synthetic fixtures only (random tiny Stage 3-shaped models). No protected data, no checkpoints.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
from torch import nn

from tools.ffn_observatory.research import component_capture as capture_module
from tools.ffn_observatory.research.component_capture import (
    CAPTURE_RESIDUAL_DELTA,
    ComponentCaptureError,
    ComponentNotCapturedError,
    ComponentRegistry,
    HeadPlan,
    TraceBudgetExceededError,
    UnsupportedArchitectureError,
    UnsupportedComponentSiteError,
    build_stage3_component_registry,
    component_capture,
    run_with_component_capture,
)
from train.stage3_model import Stage3Config, Stage3LanguageModel


def tiny_config(**overrides) -> Stage3Config:
    values = {
        "vocab_size": 1024,
        "width": 32,
        "num_layers": 3,
        "layer_types": ("mingru", "attn", "mingru"),
        "kv_dim": 8,
        "expert_hidden": 16,
        "expert_count": 2,
        "top_k_mask": 4,
        "shared_anchor_units": 0,
        "class_factored_head": True,
        "use_copy_operator": True,
        "qat": True,
        "max_seq_len": 16,
    }
    values.update(overrides)
    return Stage3Config(**values)


def build_model(config: Stage3Config, seed: int = 0) -> Stage3LanguageModel:
    torch.manual_seed(seed)
    model = Stage3LanguageModel(config)
    model.eval()
    return model


TOKENS = torch.tensor([[1, 5, 9, 5, 33, 7]])
SEQUENCE_LENGTH = 6
WIDTH = 32


def _all_module_hooks(model: nn.Module) -> int:
    count = 0
    for module in model.modules():
        count += len(module._forward_hooks) + len(module._forward_pre_hooks)
    return count


def _state_snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def test_registry_declares_real_sites_and_refuses_fake_attention_heads():
    model = build_model(tiny_config())
    registry = build_stage3_component_registry(model)
    assert registry.capturable_site_ids() == (
        "embedding",
        "layer:0/ffn",
        "layer:0/mixer",
        "layer:1/ffn",
        "layer:1/mixer",
        "layer:2/ffn",
        "layer:2/mixer",
    )
    assert registry.sites["layer:0/mixer"].capture_mode == CAPTURE_RESIDUAL_DELTA
    assert registry.sites["layer:1/mixer"].kind == "attention_mixer"
    # Stage 3 attention has no head split: a per-head site must not exist and must fail closed.
    with pytest.raises(UnsupportedComponentSiteError, match="no head split"):
        registry.require("layer:1/attention_head")
    assert "layer:1/attention_head" not in registry.sites


def test_unknown_and_absent_sites_fail_closed_with_actionable_messages():
    registry = build_stage3_component_registry(build_model(tiny_config()))
    with pytest.raises(UnsupportedComponentSiteError, match="unknown component site 'layer:9/ffn'"):
        registry.require("layer:9/ffn")
    # Adversarial: a site that exists in the topology but whose module is absent from this model.
    no_copy = build_stage3_component_registry(build_model(tiny_config(use_copy_operator=False)))
    with pytest.raises(UnsupportedComponentSiteError, match="no copy operator"):
        no_copy.require("copy_operator")
    # The copy operator is a logit-level term, never a residual site, even when present.
    with_copy = build_stage3_component_registry(build_model(tiny_config()))
    with pytest.raises(UnsupportedComponentSiteError, match="logit-level term"):
        with_copy.require("copy_operator")


def test_dense_head_model_declares_class_sites_absent():
    registry = build_stage3_component_registry(build_model(tiny_config(class_factored_head=False, vocab_size=32)))
    with pytest.raises(UnsupportedComponentSiteError, match="dense head"):
        registry.require("head/class")
    assert registry.head.dense_head is not None and registry.head.class_head is None


def test_unsupported_architecture_fails_closed():
    with pytest.raises(UnsupportedArchitectureError, match="Stage3LanguageModel only"):
        build_stage3_component_registry(nn.Linear(4, 4))


def test_capture_leaves_outputs_rng_state_and_training_mode_unchanged():
    model = build_model(tiny_config())
    model.train()
    registry = build_stage3_component_registry(model)
    with torch.no_grad():
        baseline_logits = model(TOKENS).clone()
    state_before = _state_snapshot(model)
    training_before = {name: module.training for name, module in model.named_modules()}

    torch.manual_seed(7)
    draw_before_capture = torch.rand(3)
    with component_capture(model, registry) as trace:
        # Inside the context the model is in eval mode.
        assert all(not module.training for module in model.modules())
        captured_logits = model(TOKENS).clone()
    draw_after_capture = torch.rand(3)

    torch.manual_seed(7)
    expected_first = torch.rand(3)
    expected_second = torch.rand(3)
    assert torch.equal(draw_before_capture, expected_first)
    assert torch.equal(draw_after_capture, expected_second)  # capture consumed no RNG draws

    assert torch.equal(captured_logits, baseline_logits)  # capture never changes outputs
    state_after = _state_snapshot(model)
    assert state_before.keys() == state_after.keys()
    assert all(torch.equal(state_before[name], state_after[name]) for name in state_before)
    assert {name: module.training for name, module in model.named_modules()} == training_before
    assert _all_module_hooks(model) == 0
    assert trace.closed and trace.has("layer:0/mixer")


def test_hooks_are_removed_and_rng_restored_after_budget_failure():
    model = build_model(tiny_config())
    registry = build_stage3_component_registry(model)
    # Reference stream from seed 11: the first two draws are consumed before capture, the next two are expected.
    torch.manual_seed(11)
    _ = torch.rand(2)
    expected_after_entry = torch.rand(2)

    torch.manual_seed(11)
    _ = torch.rand(2)  # state at context entry
    with pytest.raises(TraceBudgetExceededError), component_capture(model, registry, byte_budget=100):
        model(TOKENS)
    after_failure = torch.rand(2)
    assert torch.equal(after_failure, expected_after_entry)  # RNG restored to the state at context entry
    assert _all_module_hooks(model) == 0


def test_byte_budget_counts_each_tensor_exactly_and_refuses_one_byte_less():
    model = build_model(tiny_config())
    registry = build_stage3_component_registry(model)
    # Independent count: 7 increment sites (embedding + mixer and FFN per layer) and the final-norm pair,
    # each float32 tensor of shape [1, T, W] = T * W * 4 bytes.
    per_tensor_bytes = SEQUENCE_LENGTH * WIDTH * 4
    total_bytes = (7 + 2) * per_tensor_bytes
    with component_capture(model, registry, byte_budget=total_bytes) as trace:
        model(TOKENS)
    assert trace.bytes_captured == total_bytes

    with pytest.raises(TraceBudgetExceededError, match="budget is"), component_capture(
        model, registry, byte_budget=total_bytes - 1
    ):
        model(TOKENS)


def test_missing_site_is_an_error_not_a_zero_and_zero_site_is_captured_as_zero():
    model = build_model(tiny_config())
    registry = build_stage3_component_registry(model)
    # Zero the FFN down projections of layer 0 so its FFN increment is exactly zero (present, value 0).
    with torch.no_grad():
        for linear in model.mlps[0].down:
            linear.weight.zero_()
    with component_capture(model, registry, site_ids=["embedding", "layer:0/ffn"]) as trace:
        model(TOKENS)
    zero_increment = trace.require("layer:0/ffn")
    assert zero_increment.shape == (1, SEQUENCE_LENGTH, WIDTH)
    assert torch.count_nonzero(zero_increment).item() == 0
    with pytest.raises(ComponentNotCapturedError, match="not a zero value"):
        trace.require("layer:1/mixer")


def test_capture_matches_residual_stream_identity_from_hand_recorded_increments():
    model = build_model(tiny_config())
    registry = build_stage3_component_registry(model)
    with component_capture(model, registry) as trace:
        model(TOKENS)
    summed = torch.zeros(1, SEQUENCE_LENGTH, WIDTH, dtype=torch.float64)
    for site_id in registry.capturable_site_ids():
        summed += trace.require(site_id).double()
    assert trace.final_residual is not None
    assert float((summed - trace.final_residual.double()).abs().max()) < 1e-5


def test_nested_capture_and_second_forward_in_one_context_are_refused():
    model = build_model(tiny_config())
    registry = build_stage3_component_registry(model)

    def attempt_nested_capture() -> None:
        with component_capture(model, registry):
            pass  # pragma: no cover - nesting must be refused before the body runs

    with component_capture(model, registry) as outer_trace:
        assert not outer_trace.closed
        with pytest.raises(ComponentCaptureError, match="nesting is refused"):
            attempt_nested_capture()
        with pytest.raises(ComponentCaptureError, match="fired twice"):
            model(TOKENS)
            model(TOKENS)
    assert _all_module_hooks(model) == 0


def test_unsupported_request_raises_before_any_forward_pass_or_state_change():
    model = build_model(tiny_config())
    registry = build_stage3_component_registry(model)
    state_before = _state_snapshot(model)
    with pytest.raises(UnsupportedComponentSiteError), component_capture(
        model, registry, site_ids=["embedding", "layer:1/attention_head"]
    ):
        pass  # pragma: no cover - must not be reached
    assert _all_module_hooks(model) == 0
    assert all(torch.equal(state_before[name], value) for name, value in model.state_dict().items())


def test_final_norm_is_not_selectable_and_run_helper_returns_logits_and_trace():
    model = build_model(tiny_config())
    registry = build_stage3_component_registry(model)
    with pytest.raises(UnsupportedComponentSiteError, match="always captured"), component_capture(
        model, registry, site_ids=["final_norm"]
    ):
        pass  # pragma: no cover
    logits, trace = run_with_component_capture(model, registry, TOKENS, site_ids=["embedding"])
    assert logits.shape == (1, SEQUENCE_LENGTH, 1024)
    assert trace.has("embedding") and not trace.has("layer:0/mixer")
    assert trace.final_norm_output is not None and trace.final_norm_output.shape == (1, SEQUENCE_LENGTH, WIDTH)


def test_invalid_budget_and_empty_site_list_are_rejected():
    model = build_model(tiny_config())
    registry = build_stage3_component_registry(model)
    with pytest.raises(ValueError, match="byte_budget must be positive"), component_capture(
        model, registry, byte_budget=0
    ):
        pass  # pragma: no cover
    with pytest.raises(ValueError, match="at least one site"), component_capture(model, registry, site_ids=[]):
        pass  # pragma: no cover


def test_registry_dataclass_is_frozen_so_capability_declarations_cannot_drift_silently():
    registry = build_stage3_component_registry(build_model(tiny_config()))
    assert isinstance(registry, ComponentRegistry)
    with pytest.raises(dataclasses.FrozenInstanceError):
        registry.architecture_id = "changed"  # type: ignore[misc]
    assert isinstance(registry.head, HeadPlan)
    assert capture_module.STAGE3_ARCHITECTURE_ID == registry.architecture_id

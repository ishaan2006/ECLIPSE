import pytest
import torch
from torch import nn

from tools.ffn_observatory.interventions import model_state_digest
from tools.ffn_observatory.research.activation_patching import (
    PatchError,
    activation_patch,
    patch_activations,
)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(2, 2, bias=False)
        self.second = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.first.weight.copy_(torch.eye(2))
            self.second.weight.copy_(torch.tensor([[2.0, -3.0]]))

    def forward(self, x):
        return self.second(self.first(x))


def test_identity_patch_is_bit_exact_and_recomputes_downstream():
    model = Toy()
    value = torch.tensor([[4.0, 5.0]])
    result = patch_activations(model, model.first, value, lambda: model(value), location="hidden")
    assert torch.equal(result.baseline, torch.tensor([[-7.0]]))
    assert torch.equal(result.patched, result.baseline)
    changed = patch_activations(model, model.first, torch.tensor([[5.0, 4.0]]), lambda: model(value))
    assert torch.equal(changed.patched, torch.tensor([[-2.0]]))


def test_bad_alignment_shape_and_missing_zero_are_rejected():
    model = Toy()
    with pytest.raises(ValueError, match="alignment"), activation_patch(
        model, model.first, torch.zeros(1, 2), alignment="token_ids_only"
    ):
        pass
    with pytest.raises(ValueError, match="shapes"), activation_patch(
        model, model.first, torch.zeros(2, 2)
    ):
        model(torch.ones(1, 2))
    # Zero is a defined donor tensor; unavailable (None) is rejected explicitly.
    with pytest.raises(TypeError, match="tensor"), activation_patch(model, model.first, None):
        pass


def test_exception_restores_hooks_parameters_and_outputs():
    model = Toy()
    x = torch.tensor([[2.0, 1.0]])
    before_hash, before_output = model_state_digest(model), model(x).detach().clone()
    with pytest.raises(RuntimeError, match="mid intervention"), activation_patch(
        model, model.first, torch.zeros_like(x)
    ):
        raise RuntimeError("mid intervention")
    assert model_state_digest(model) == before_hash
    assert torch.equal(model(x), before_output)
    assert len(model.first._forward_hooks) == 0


def test_nested_intervention_is_refused_and_outer_recovers():
    model = Toy()
    with activation_patch(model, model.first, torch.zeros(1, 2)), pytest.raises(
        PatchError, match="nested"
    ), activation_patch(model, model.first, torch.ones(1, 2)):
        pass

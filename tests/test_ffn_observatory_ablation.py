import pytest
import torch
from torch import nn

from tools.ffn_observatory.ablation import AblationSpec, run_ablation
from tools.ffn_observatory.interventions import intervention


class TinyFFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.expert_count = 1
        self.routed_units = 2
        self.shared_anchor_units = 0
        self.router = nn.Linear(2, 1, bias=False)
        self.down = nn.ModuleList([nn.Linear(2, 2, bias=False)])
        with torch.no_grad():
            self.router.weight.zero_()
            self.down[0].weight.copy_(torch.eye(2))

    def forward(self, x):
        route = self.router(x).argmax(-1)
        hidden = x.relu()
        return x + self.down[0](hidden) * route.unsqueeze(-1).to(x.dtype).add(1)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.ffn = TinyFFN()

    def forward(self, x):
        return self.ffn(x)


@pytest.fixture
def model_and_input():
    model = TinyModel().eval()
    x = torch.tensor([[[2.0, 3.0]]])
    return model, x


def test_contributing_neuron_ablation_changes_output(model_and_input):
    model, x = model_and_input
    result = run_ablation(model, model.ffn, x, AblationSpec("layer:0/routed:0", "zero_neuron", neuron_index=0))
    torch.testing.assert_close(result["baseline"], torch.tensor([[[4.0, 6.0]]]))
    torch.testing.assert_close(result["intervention"], torch.tensor([[[2.0, 6.0]]]))
    assert torch.equal(result["baseline"], result["control"])
    assert result["manifest"]["ablated_checkpoint_saved"] is False


def test_noncontributing_neuron_has_zero_output_change(model_and_input):
    model, _ = model_and_input
    x = torch.tensor([[[0.0, 3.0]]])
    result = run_ablation(model, model.ffn, x, AblationSpec("layer:0/routed:0", "zero_neuron", neuron_index=0))
    assert torch.equal(result["baseline"], result["intervention"])
    assert result["manifest"]["metric_deltas"]["changed_element_count"] == 0


def test_exception_removes_hooks_and_restores_baseline(model_and_input):
    model, x = model_and_input
    baseline = model(x).clone()
    target = model.ffn.down[0]
    with (
        pytest.raises(RuntimeError, match="fixture failure"),
        intervention(model, model.ffn, bank_identifier="layer:0/routed:0", kind="zero_neuron", neuron_index=0),
    ):
        assert len(target._forward_pre_hooks) == 1
        raise RuntimeError("fixture failure")
    assert len(target._forward_pre_hooks) == 0
    assert torch.equal(model(x), baseline)

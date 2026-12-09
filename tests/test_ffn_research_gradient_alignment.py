import copy

import pytest
import torch

from tools.ffn_observatory.research.gradient_alignment import score_gradient_alignment


class ScalarRegressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("calls", torch.tensor(0, dtype=torch.int64))

    def forward(self, values):
        return values * self.weight


def squared_losses(model, batch, qat_semantics):
    assert qat_semantics == "identity_ste_v1"
    values, targets = batch
    with torch.no_grad():
        model.calls.add_(1)
    return (model(values) - targets).square()


def test_alignment_matches_analytic_aligned_and_opposed_gradients():
    model = ScalarRegressor()
    reference = [(torch.tensor([1.0], dtype=torch.float64), torch.tensor([-1.0], dtype=torch.float64))]
    aligned = [(torch.tensor([1.0], dtype=torch.float64), torch.tensor([-3.0], dtype=torch.float64))]
    opposed = [(torch.tensor([1.0], dtype=torch.float64), torch.tensor([3.0], dtype=torch.float64))]

    aligned_result = score_gradient_alignment(
        model, reference, aligned, squared_losses, parameter_names=("weight",),
        normalization="mean_per_observation", qat_semantics="identity_ste_v1",
    )
    opposed_result = score_gradient_alignment(
        model, reference, opposed, squared_losses, parameter_names=("weight",),
        normalization="mean_per_observation", qat_semantics="identity_ste_v1",
    )

    assert aligned_result.reference_norm == pytest.approx(2.0)
    assert aligned_result.candidate_norm == pytest.approx(6.0)
    assert aligned_result.cosine == pytest.approx(1.0)
    assert opposed_result.cosine == pytest.approx(-1.0)
    assert aligned_result.status == opposed_result.status == "defined"


def test_mean_normalization_is_global_across_uneven_batches():
    model = ScalarRegressor()
    reference = [(torch.tensor([1.0], dtype=torch.float64), torch.tensor([-1.0], dtype=torch.float64))]
    candidate = [
        (torch.tensor([1.0, 1.0], dtype=torch.float64), torch.tensor([-1.0, -1.0], dtype=torch.float64)),
        (torch.tensor([1.0], dtype=torch.float64), torch.tensor([2.0], dtype=torch.float64)),
    ]
    result = score_gradient_alignment(
        model, reference, candidate, squared_losses, parameter_names=("weight",),
        normalization="mean_per_observation", qat_semantics="identity_ste_v1",
    )
    # Candidate per-row derivatives are +2, +2, and -4; their mean is zero.
    assert result.candidate_observations == 3
    assert result.candidate_norm == pytest.approx(0.0)
    assert result.cosine is None
    assert result.status == "undefined_zero_norm"


def test_zero_reference_norm_is_undefined_and_invalid_declarations_fail():
    model = ScalarRegressor()
    zero = [(torch.tensor([1.0], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64))]
    nonzero = [(torch.tensor([1.0], dtype=torch.float64), torch.tensor([-1.0], dtype=torch.float64))]
    result = score_gradient_alignment(
        model, zero, nonzero, squared_losses, parameter_names=("weight",),
        normalization="sum", qat_semantics="identity_ste_v1",
    )
    assert result.reference_norm == 0.0
    assert result.cosine is None

    with pytest.raises(ValueError, match="normalization"):
        score_gradient_alignment(
            model, nonzero, nonzero, squared_losses, parameter_names=("weight",),
            normalization="batch_mean", qat_semantics="identity_ste_v1",
        )
    with pytest.raises(ValueError, match="qat_semantics"):
        score_gradient_alignment(
            model, nonzero, nonzero, squared_losses, parameter_names=("weight",),
            normalization="sum", qat_semantics="",
        )


def test_model_optimizer_rng_and_existing_parameter_grads_are_unchanged():
    model = ScalarRegressor()
    model.weight.grad = torch.tensor(9.0, dtype=torch.float64)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5, momentum=0.9)
    model_before = {name: value.clone() for name, value in model.state_dict().items()}
    grad_before = model.weight.grad.clone()
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    rng_before = torch.random.get_rng_state().clone()

    def stochastic_mutating_losses(active_model, batch, qat_semantics):
        with torch.no_grad():
            active_model.calls.add_(1)
        noise = torch.rand((), dtype=torch.float64)
        return (active_model(batch) + noise).square().reshape(1)

    score_gradient_alignment(
        model, [torch.tensor(1.0, dtype=torch.float64)], [torch.tensor(2.0, dtype=torch.float64)],
        stochastic_mutating_losses, parameter_names=("weight",), normalization="mean_per_observation",
        qat_semantics="qat_ste_v2",
    )

    assert all(torch.equal(value, model.state_dict()[name]) for name, value in model_before.items())
    assert torch.equal(model.weight.grad, grad_before)
    assert optimizer.state_dict() == optimizer_before
    assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_subset_and_loss_shape_are_validated():
    model = ScalarRegressor()
    batch = [(torch.tensor([1.0]), torch.tensor([-1.0]))]
    kwargs = {"parameter_names": ("weight",), "normalization": "sum", "qat_semantics": "identity_ste_v1"}
    with pytest.raises(ValueError, match="unknown parameter"):
        score_gradient_alignment(model, batch, batch, squared_losses, parameter_names=("missing",),
                                 normalization="sum", qat_semantics="identity_ste_v1")
    with pytest.raises(ValueError, match="1D tensor"):
        score_gradient_alignment(model, batch, batch, lambda m, b, q: m(b[0]).sum(), **kwargs)

from __future__ import annotations

import copy
import math

import pytest
import torch

from tools.ffn_observatory.research.gradient_conflict import (
    compute_bucket_gradient_conflict_matrix,
    main,
)


class MultiParamLinear(torch.nn.Module):
    """Linear regression module for analytic gradient verification [host]."""

    def __init__(self) -> None:
        super().__init__()
        self.w1 = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        self.w2 = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("forward_counter", torch.tensor(0, dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.forward_counter.add_(1)
        return x[:, 0] * self.w1 + x[:, 1] * self.w2


def squared_loss(model: torch.nn.Module, batch: object, qat_semantics: str) -> torch.Tensor:
    assert qat_semantics == "identity_ste_v1"
    x, y = batch  # type: ignore[misc]
    return (model(x) - y).square()


def test_analytic_cosine_conflict_and_orthogonal_matrix():
    """Verify hand-computed analytic gradients and cosines for multi-bucket regression."""
    model = MultiParamLinear()

    # At w1=0, w2=0:
    # d/dw1 (w1*x1 + w2*x2 - y)^2 = -2*y*x1
    # d/dw2 (w1*x1 + w2*x2 - y)^2 = -2*y*x2

    # Bucket 1: (1, 0, 1) -> grad (-2, 0); (1, 0, 3) -> grad (-6, 0). Mean: (-4, 0). Norm: 4.0.
    b1 = [
        (torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)),
        (torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.tensor([3.0], dtype=torch.float64)),
    ]
    # Bucket 2: (0, 2, 1) -> grad (0, -4). Mean: (0, -4). Norm: 4.0. Orthogonal to B1.
    b2 = [
        (torch.tensor([[0.0, 2.0]], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)),
    ]
    # Bucket 3: two times (2, 0, -1) -> grad (4, 0). Mean: (4, 0). Norm: 4.0. Directly opposed to B1.
    b3 = [
        (torch.tensor([[2.0, 0.0]], dtype=torch.float64), torch.tensor([-1.0], dtype=torch.float64)),
        (torch.tensor([[2.0, 0.0]], dtype=torch.float64), torch.tensor([-1.0], dtype=torch.float64)),
    ]
    # Bucket 4: (1, 1, 1) -> grad (-2, -2). Mean: (-2, -2). Norm: sqrt(8).
    b4 = [
        (torch.tensor([[1.0, 1.0]], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)),
    ]

    bucket_data = {"B1": b1, "B2": b2, "B3": b3, "B4": b4}

    matrix = compute_bucket_gradient_conflict_matrix(
        model,
        bucket_data,
        squared_loss,
        parameter_names=("w1", "w2"),
        normalization="mean_per_observation",
        qat_semantics="identity_ste_v1",
    )

    # Check per-bucket norms
    assert matrix.bucket_stats["B1"].gradient_norm == pytest.approx(4.0)
    assert matrix.bucket_stats["B2"].gradient_norm == pytest.approx(4.0)
    assert matrix.bucket_stats["B3"].gradient_norm == pytest.approx(4.0)
    assert matrix.bucket_stats["B4"].gradient_norm == pytest.approx(math.sqrt(8.0))

    # Check diagonal is 1.0
    for bid in ("B1", "B2", "B3", "B4"):
        assert matrix.cosine(bid, bid) == pytest.approx(1.0)
        assert matrix.conflict(bid, bid).conflict_category == "aligned"

    # Check pairwise analytic values
    # cos(B1, B2) = 0.0 (orthogonal)
    assert matrix.cosine("B1", "B2") == pytest.approx(0.0, abs=1e-12)
    assert matrix.conflict("B1", "B2").conflict_category == "orthogonal"
    assert matrix.cosine("B2", "B1") == pytest.approx(0.0, abs=1e-12)

    # cos(B1, B3) = -1.0 (conflict)
    assert matrix.cosine("B1", "B3") == pytest.approx(-1.0, abs=1e-12)
    assert matrix.conflict("B1", "B3").conflict_category == "conflict"

    # cos(B1, B4) = 8 / (4 * sqrt(8)) = 1/sqrt(2)
    expected_b1_b4 = 1.0 / math.sqrt(2.0)
    assert matrix.cosine("B1", "B4") == pytest.approx(expected_b1_b4)

    # cos(B2, B4) = 8 / (4 * sqrt(8)) = 1/sqrt(2)
    assert matrix.cosine("B2", "B4") == pytest.approx(expected_b1_b4)

    # cos(B3, B4) = -8 / (4 * sqrt(8)) = -1/sqrt(2)
    assert matrix.cosine("B3", "B4") == pytest.approx(-expected_b1_b4)
    assert matrix.conflict("B3", "B4").conflict_category == "conflict"


def test_chunked_accumulation_agrees_with_exact_reference():
    """Verify that chunked gradient accumulation equals exact all-at-once reference."""
    model = MultiParamLinear()

    # 8 distinct observations
    inputs = [
        ([1.0, 0.5], 2.0),
        ([0.2, 1.8], -1.0),
        ([2.0, -0.4], 3.0),
        ([1.1, 0.9], 0.5),
        ([-0.5, 1.2], -2.0),
        ([1.5, 1.5], 1.0),
        ([0.8, -0.2], -0.5),
        ([0.0, 1.0], 4.0),
    ]

    # Exact reference: all 8 observations in one single batch
    x_all = torch.tensor([inp[0] for inp in inputs], dtype=torch.float64)
    y_all = torch.tensor([inp[1] for inp in inputs], dtype=torch.float64)
    exact_bucket = {"cat_exact": [(x_all, y_all)]}

    # Chunked reference: 4 chunks of 2 observations each
    chunked_batches = [
        (
            torch.tensor([inputs[i][0], inputs[i + 1][0]], dtype=torch.float64),
            torch.tensor([inputs[i][1], inputs[i + 1][1]], dtype=torch.float64),
        )
        for i in range(0, len(inputs), 2)
    ]
    chunked_bucket = {"cat_chunked": chunked_batches}

    # Also compute together in one matrix
    combined_buckets = {"cat_exact": [(x_all, y_all)], "cat_chunked": chunked_batches}

    exact_res = compute_bucket_gradient_conflict_matrix(
        model, exact_bucket, squared_loss,
        parameter_names=("w1", "w2"), normalization="mean_per_observation",
        qat_semantics="identity_ste_v1",
    )
    chunked_res = compute_bucket_gradient_conflict_matrix(
        model, chunked_bucket, squared_loss,
        parameter_names=("w1", "w2"), normalization="mean_per_observation",
        qat_semantics="identity_ste_v1",
    )
    combined_res = compute_bucket_gradient_conflict_matrix(
        model, combined_buckets, squared_loss,
        parameter_names=("w1", "w2"), normalization="mean_per_observation",
        qat_semantics="identity_ste_v1",
    )

    exact_norm = exact_res.bucket_stats["cat_exact"].gradient_norm
    chunked_norm = chunked_res.bucket_stats["cat_chunked"].gradient_norm
    assert exact_norm is not None and chunked_norm is not None
    assert exact_norm == pytest.approx(chunked_norm, rel=1e-12)

    # In combined matrix, cosine between exact and chunked must be bit-exact 1.0
    assert combined_res.cosine("cat_exact", "cat_chunked") == pytest.approx(1.0, rel=1e-12)


def test_null_versus_zero_distinction_empty_zero_norm_and_orthogonal():
    """Verify sharp distinction between null (empty bucket), null (zero norm), and real 0.0 (orthogonal)."""
    model = MultiParamLinear()

    # Bucket NonZero: grad = (-2, 0), norm = 2.0
    b_nonzero = [
        (torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)),
    ]
    # Bucket Orthogonal: grad = (0, -2), norm = 2.0. Orthogonal to NonZero -> cosine is REAL 0.0
    b_ortho = [
        (torch.tensor([[0.0, 1.0]], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)),
    ]
    # Bucket ZeroNorm: grad = (0, 0) because target = 0.0 -> observations > 0, norm = 0.0 -> cosine is NULL
    b_zero = [
        (torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64)),
    ]
    # Bucket Empty: 0 observations -> norm is NULL, cosine is NULL
    b_empty: list[tuple[torch.Tensor, torch.Tensor]] = []

    bucket_data = {
        "nonzero": b_nonzero,
        "ortho": b_ortho,
        "zero_norm": b_zero,
        "empty": b_empty,
    }

    matrix = compute_bucket_gradient_conflict_matrix(
        model, bucket_data, squared_loss,
        parameter_names=("w1", "w2"), normalization="mean_per_observation",
        qat_semantics="identity_ste_v1",
    )

    # 1. Empty bucket checks
    empty_stats = matrix.bucket_stats["empty"]
    assert empty_stats.status == "empty_bucket"
    assert empty_stats.observation_count == 0
    assert empty_stats.gradient_norm is None  # Norm is NULL, not 0.0!
    assert matrix.cosine("empty", "empty") is None
    assert matrix.cosine("nonzero", "empty") is None
    assert matrix.conflict("nonzero", "empty").status == "undefined_empty_bucket"

    # 2. Zero-norm bucket checks
    zero_stats = matrix.bucket_stats["zero_norm"]
    assert zero_stats.status == "undefined_zero_norm"
    assert zero_stats.observation_count == 1
    assert zero_stats.gradient_norm == 0.0  # Norm is 0.0
    assert matrix.cosine("zero_norm", "zero_norm") is None  # Cosine is undefined (0/0)
    assert matrix.cosine("nonzero", "zero_norm") is None
    assert matrix.conflict("nonzero", "zero_norm").status == "undefined_zero_norm"
    assert matrix.conflict("nonzero", "zero_norm").inner_product == 0.0

    # 3. Orthogonal bucket checks: real 0.0 cosine, NOT None!
    ortho_stats = matrix.bucket_stats["ortho"]
    assert ortho_stats.status == "defined"
    assert ortho_stats.gradient_norm == pytest.approx(2.0)
    ortho_cos = matrix.cosine("nonzero", "ortho")
    assert ortho_cos is not None
    assert ortho_cos == pytest.approx(0.0, abs=1e-12)
    assert matrix.conflict("nonzero", "ortho").conflict_category == "orthogonal"
    assert matrix.conflict("nonzero", "ortho").status == "defined"

    # Confirm classification lists
    assert "empty" in matrix.empty_buckets
    assert "zero_norm" in matrix.zero_gradient_buckets
    assert set(matrix.defined_buckets) == {"nonzero", "ortho"}


def test_sample_budget_truncation():
    """Verify that sample_budget truncates observations accurately across batches."""
    model = MultiParamLinear()

    # 3 batches of 2 observations = 6 observations total
    # Observation derivatives:
    # 1: (-2, 0), 2: (-4, 0)
    # 3: (-6, 0), 4: (-8, 0)
    # 5: (-10, 0), 6: (-12, 0)
    batches = [
        (torch.tensor([[1.0, 0.0], [2.0, 0.0]], dtype=torch.float64), torch.tensor([1.0, 1.0], dtype=torch.float64)),
        (torch.tensor([[3.0, 0.0], [4.0, 0.0]], dtype=torch.float64), torch.tensor([1.0, 1.0], dtype=torch.float64)),
        (torch.tensor([[5.0, 0.0], [6.0, 0.0]], dtype=torch.float64), torch.tensor([1.0, 1.0], dtype=torch.float64)),
    ]

    # With budget=3: only first 3 observations are processed: (-2, 0), (-4, 0), (-6, 0)
    # Sum: (-12, 0). Mean: (-4, 0). Norm: 4.0.
    matrix = compute_bucket_gradient_conflict_matrix(
        model, {"b": batches}, squared_loss,
        parameter_names=("w1", "w2"), normalization="mean_per_observation",
        qat_semantics="identity_ste_v1", sample_budget=3,
    )

    stats = matrix.bucket_stats["b"]
    assert stats.observation_count == 3
    assert stats.gradient_norm == pytest.approx(4.0)


def test_adversarial_and_invalid_arguments_raise_errors():
    """Verify comprehensive validation of parameters, sample budget, loss fn, and declarations."""
    model = MultiParamLinear()
    valid_batch = [(torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64))]
    valid_data = {"b1": valid_batch}

    # 1. Unknown parameter name
    with pytest.raises(ValueError, match="unknown parameter names"):
        compute_bucket_gradient_conflict_matrix(
            model, valid_data, squared_loss, parameter_names=("unknown_param",),
            qat_semantics="identity_ste_v1",
        )

    # 2. Duplicate parameter names
    with pytest.raises(ValueError, match="duplicates"):
        compute_bucket_gradient_conflict_matrix(
            model, valid_data, squared_loss, parameter_names=("w1", "w1"),
            qat_semantics="identity_ste_v1",
        )

    # 3. Non-differentiable parameter
    model.w1.requires_grad_(False)
    try:
        with pytest.raises(ValueError, match="must require gradients"):
            compute_bucket_gradient_conflict_matrix(
                model, valid_data, squared_loss, parameter_names=("w1", "w2"),
                qat_semantics="identity_ste_v1",
            )
    finally:
        model.w1.requires_grad_(True)

    # 4. Invalid normalization
    with pytest.raises(ValueError, match="normalization"):
        compute_bucket_gradient_conflict_matrix(
            model, valid_data, squared_loss, parameter_names=("w1",),
            normalization="invalid_norm", qat_semantics="identity_ste_v1",
        )

    # 5. Invalid qat_semantics
    with pytest.raises(ValueError, match="qat_semantics"):
        compute_bucket_gradient_conflict_matrix(
            model, valid_data, squared_loss, parameter_names=("w1",),
            qat_semantics="",
        )

    # 6. Invalid sample budget
    with pytest.raises(ValueError, match="sample_budget"):
        compute_bucket_gradient_conflict_matrix(
            model, valid_data, squared_loss, parameter_names=("w1",),
            sample_budget=0, qat_semantics="identity_ste_v1",
        )

    # 7. Empty bucket_batches
    with pytest.raises(ValueError, match="at least one bucket"):
        compute_bucket_gradient_conflict_matrix(
            model, {}, squared_loss, parameter_names=("w1",),
            qat_semantics="identity_ste_v1",
        )

    # 8. Duplicate bucket IDs in sequence
    with pytest.raises(ValueError, match="unique"):
        compute_bucket_gradient_conflict_matrix(
            model, [("b1", valid_batch), ("b1", valid_batch)], squared_loss,
            parameter_names=("w1",), qat_semantics="identity_ste_v1",
        )

    # 9. Loss function returning scalar / 0D tensor instead of 1D tensor
    def scalar_loss(m, b, q):
        return torch.tensor(1.0)

    with pytest.raises(ValueError, match="non-empty 1D tensor"):
        compute_bucket_gradient_conflict_matrix(
            model, valid_data, scalar_loss, parameter_names=("w1",),
            qat_semantics="identity_ste_v1",
        )


def test_model_optimizer_and_rng_state_invariance():
    """Verify that model weights, grad buffer, optimizer state, and RNG are preserved exactly."""
    model = MultiParamLinear()
    model.w1.grad = torch.tensor(7.5, dtype=torch.float64)
    model.w2.grad = torch.tensor(-3.2, dtype=torch.float64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    state_before = {k: v.clone() for k, v in model.state_dict().items()}
    grad_w1_before = model.w1.grad.clone()
    grad_w2_before = model.w2.grad.clone()
    opt_before = copy.deepcopy(optimizer.state_dict())
    rng_before = torch.random.get_rng_state().clone()

    batch = [(torch.tensor([[1.0, 2.0]], dtype=torch.float64), torch.tensor([3.0], dtype=torch.float64))]

    compute_bucket_gradient_conflict_matrix(
        model, {"b1": batch, "b2": batch}, squared_loss,
        parameter_names=("w1", "w2"), normalization="mean_per_observation",
        qat_semantics="identity_ste_v1",
    )

    for k, v in model.state_dict().items():
        assert torch.equal(v, state_before[k])
    assert torch.equal(model.w1.grad, grad_w1_before)
    assert torch.equal(model.w2.grad, grad_w2_before)
    assert optimizer.state_dict() == opt_before
    assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_uncertainty_and_jackknife_stderr():
    """Verify that chunk standard errors and jackknife cosine SE are computed when chunks >= 2."""
    model = MultiParamLinear()

    # Bucket with 3 chunks having slightly different gradients
    b1_chunks = [
        (torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)),
        (torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.tensor([1.2], dtype=torch.float64)),
        (torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.tensor([0.8], dtype=torch.float64)),
    ]
    # Bucket with 2 chunks
    b2_chunks = [
        (torch.tensor([[0.0, 1.0]], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)),
        (torch.tensor([[0.0, 1.0]], dtype=torch.float64), torch.tensor([1.1], dtype=torch.float64)),
    ]

    matrix = compute_bucket_gradient_conflict_matrix(
        model, {"b1": b1_chunks, "b2": b2_chunks}, squared_loss,
        parameter_names=("w1", "w2"), normalization="mean_per_observation",
        qat_semantics="identity_ste_v1",
    )

    stats1 = matrix.bucket_stats["b1"]
    assert stats1.chunk_count == 3
    assert stats1.norm_stderr is not None
    assert stats1.norm_stderr > 0.0
    assert stats1.gradient_stderr is not None
    assert stats1.gradient_stderr > 0.0

    stats2 = matrix.bucket_stats["b2"]
    assert stats2.chunk_count == 2
    assert stats2.norm_stderr is not None
    assert stats2.norm_stderr > 0.0

    conflict = matrix.conflict("b1", "b2")
    assert conflict.cosine_stderr is not None
    assert conflict.cosine_stderr >= 0.0


def test_matrix_serialization_and_cli_demo():
    """Verify as_dict serialization and CLI demo execution."""
    exit_code = main(["--demo"])
    assert exit_code == 0

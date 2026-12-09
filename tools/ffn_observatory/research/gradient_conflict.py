"""Bucket gradient conflict matrix for multi-bucket training diagnostics [host].

Computes pairwise cosines and inner products of bucket-mean gradients under
matched model state, loss function, parameter subsets, and sample budgets.
Exposes gradient norms, observation counts, uncertainty (chunk-level SE and
jackknife cosine SE), zero-gradient buckets, and null for empty buckets.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch

LossFunction = Callable[[torch.nn.Module, object, str], torch.Tensor]


@dataclass(frozen=True)
class BucketGradientStats:
    """Gradient statistics for a single bucket [host]."""

    bucket_id: str
    status: str  # "defined", "empty_bucket", "undefined_zero_norm"
    observation_count: int
    chunk_count: int
    gradient_norm: float | None
    norm_stderr: float | None
    gradient_stderr: float | None
    small_sample_uncertainty: bool


@dataclass(frozen=True)
class PairwiseGradientConflict:
    """Pairwise gradient conflict and alignment metrics for two buckets [host]."""

    bucket_a: str
    bucket_b: str
    cosine: float | None
    inner_product: float | None
    status: str  # "defined", "undefined_empty_bucket", "undefined_zero_norm"
    conflict_category: str  # "conflict", "aligned", "orthogonal", "undefined"
    cosine_stderr: float | None


@dataclass(frozen=True)
class GradientConflictMatrix:
    """Full pairwise bucket gradient conflict matrix and diagnostics [host]."""

    bucket_ids: tuple[str, ...]
    parameter_names: tuple[str, ...]
    normalization: str
    qat_semantics: str
    sample_budget: int | None
    bucket_stats: dict[str, BucketGradientStats]
    cosine_matrix: list[list[float | None]]
    inner_product_matrix: list[list[float | None]]
    pairwise_conflicts: dict[tuple[str, str], PairwiseGradientConflict]
    zero_gradient_buckets: tuple[str, ...]
    empty_buckets: tuple[str, ...]
    defined_buckets: tuple[str, ...]

    def cosine(self, bucket_a: str, bucket_b: str) -> float | None:
        """Return the pairwise cosine similarity for bucket_a and bucket_b."""
        pair = (bucket_a, bucket_b)
        if pair in self.pairwise_conflicts:
            return self.pairwise_conflicts[pair].cosine
        reverse_pair = (bucket_b, bucket_a)
        if reverse_pair in self.pairwise_conflicts:
            return self.pairwise_conflicts[reverse_pair].cosine
        raise KeyError(f"Unknown bucket pair: ({bucket_a!r}, {bucket_b!r})")

    def conflict(self, bucket_a: str, bucket_b: str) -> PairwiseGradientConflict:
        """Return the pairwise conflict object for bucket_a and bucket_b."""
        pair = (bucket_a, bucket_b)
        if pair in self.pairwise_conflicts:
            return self.pairwise_conflicts[pair]
        reverse_pair = (bucket_b, bucket_a)
        if reverse_pair in self.pairwise_conflicts:
            return self.pairwise_conflicts[reverse_pair]
        raise KeyError(f"Unknown bucket pair: ({bucket_a!r}, {bucket_b!r})")

    def as_dict(self) -> dict[str, Any]:
        """Serialize matrix results to a plain Python dictionary."""
        return {
            "label": "[host]",
            "bucket_ids": list(self.bucket_ids),
            "parameter_names": list(self.parameter_names),
            "normalization": self.normalization,
            "qat_semantics": self.qat_semantics,
            "sample_budget": self.sample_budget,
            "bucket_stats": {
                bucket_id: asdict(stats) for bucket_id, stats in self.bucket_stats.items()
            },
            "cosine_matrix": self.cosine_matrix,
            "inner_product_matrix": self.inner_product_matrix,
            "zero_gradient_buckets": list(self.zero_gradient_buckets),
            "empty_buckets": list(self.empty_buckets),
            "defined_buckets": list(self.defined_buckets),
            "pairwise_conflicts": [
                asdict(conflict) for conflict in self.pairwise_conflicts.values()
            ],
        }

    def render_ascii_matrix(self) -> str:
        """Render a readable text summary of the conflict matrix [host]."""
        lines = [
            "Bucket Gradient Conflict Matrix [host]",
            f"Parameters: {', '.join(self.parameter_names)}",
            f"Normalization: {self.normalization} | QAT: {self.qat_semantics}",
            f"Sample budget: {self.sample_budget if self.sample_budget is not None else 'unlimited'}",
            "",
            "Per-bucket diagnostics:",
            f"{'Bucket':<16} {'Status':<22} {'Rows':>6} {'Chunks':>6} {'Grad Norm':>12} {'Norm SE':>10} {'Grad SE':>10}",
            "-" * 86,
        ]
        for bucket_id in self.bucket_ids:
            stats = self.bucket_stats[bucket_id]
            norm_str = f"{stats.gradient_norm:.4e}" if stats.gradient_norm is not None else "null"
            norm_se_str = f"{stats.norm_stderr:.4e}" if stats.norm_stderr is not None else "null"
            grad_se_str = f"{stats.gradient_stderr:.4e}" if stats.gradient_stderr is not None else "null"
            lines.append(
                f"{stats.bucket_id:<16} {stats.status:<22} {stats.observation_count:>6} {stats.chunk_count:>6} "
                f"{norm_str:>12} {norm_se_str:>10} {grad_se_str:>10}"
            )
        lines.append("")
        lines.append("Pairwise Cosine Matrix:")
        col_width = 12
        header = f"{'':<16}" + "".join(f"{bid:>{col_width}}" for bid in self.bucket_ids)
        lines.append(header)
        lines.append("-" * len(header))
        for i, row_id in enumerate(self.bucket_ids):
            row_items = []
            for j in range(len(self.bucket_ids)):
                val = self.cosine_matrix[i][j]
                val_str = f"{val:+.4f}" if val is not None else "null"
                row_items.append(f"{val_str:>{col_width}}")
            lines.append(f"{row_id:<16}" + "".join(row_items))
        return "\n".join(lines)


def _capture_rng_states() -> tuple[torch.Tensor, list[torch.Tensor] | None, torch.Tensor | None]:
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    mps_state = None
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        mps_state = torch.mps.get_rng_state()
    return cpu_state, cuda_states, mps_state


def _restore_rng_states(
    states: tuple[torch.Tensor, list[torch.Tensor] | None, torch.Tensor | None],
) -> None:
    cpu_state, cuda_states, mps_state = states
    torch.random.set_rng_state(cpu_state)
    if cuda_states is not None:
        torch.cuda.set_rng_state_all(cuda_states)
    if mps_state is not None:
        torch.mps.set_rng_state(mps_state)


def _parameter_subset(
    model: torch.nn.Module, parameter_names: tuple[str, ...]
) -> tuple[torch.nn.Parameter, ...]:
    if not parameter_names or len(set(parameter_names)) != len(parameter_names):
        raise ValueError("parameter_names must be a non-empty sequence without duplicates")
    parameters = dict(model.named_parameters())
    missing = [name for name in parameter_names if name not in parameters]
    if missing:
        raise ValueError(f"unknown parameter names: {missing}")
    selected = tuple(parameters[name] for name in parameter_names)
    if any(not parameter.requires_grad for parameter in selected):
        raise ValueError("every selected parameter must require gradients")
    return selected


def _accumulate_bucket_chunks(
    model: torch.nn.Module,
    batches: Iterable[object],
    loss_fn: LossFunction,
    parameters: tuple[torch.nn.Parameter, ...],
    *,
    sample_budget: int | None,
    qat_semantics: str,
) -> tuple[list[tuple[torch.Tensor, int]], int]:
    """Process batches for one bucket and return chunk gradients and total observation count.

    Each chunk tuple contains (unnormalized_gradient_sum_tensor, observation_count).
    Gradients are detached and single-batch graphs are immediately freed.
    """
    chunks: list[tuple[torch.Tensor, int]] = []
    total_observations = 0

    for batch in batches:
        if sample_budget is not None and total_observations >= sample_budget:
            break

        losses = loss_fn(model, batch, qat_semantics)
        if not isinstance(losses, torch.Tensor) or losses.ndim != 1 or losses.numel() == 0:
            raise ValueError("loss_fn must return a non-empty 1D tensor of per-observation losses")

        if sample_budget is not None:
            remaining = sample_budget - total_observations
            if remaining < losses.numel():
                losses = losses[:remaining]

        obs_count = losses.numel()
        if obs_count == 0:
            continue

        grads = torch.autograd.grad(
            losses.sum(), parameters, allow_unused=True, retain_graph=False, create_graph=False
        )
        parts = []
        for parameter, grad in zip(parameters, grads, strict=True):
            part = torch.zeros_like(parameter) if grad is None else grad.detach()
            parts.append(part.reshape(-1))
        chunk_vector = torch.cat(parts)

        chunks.append((chunk_vector, obs_count))
        total_observations += obs_count

    return chunks, total_observations


def _jackknife_cosine_stderr(
    chunks_a: list[tuple[torch.Tensor, int]],
    chunks_b: list[tuple[torch.Tensor, int]],
    mean_a: torch.Tensor,
    mean_b: torch.Tensor,
    norm_a: float,
    norm_b: float,
    *,
    normalization: str,
) -> float | None:
    """Compute leave-one-chunk-out jackknife standard error for cosine(mean_a, mean_b)."""
    ca = len(chunks_a)
    cb = len(chunks_b)
    if ca < 2 and cb < 2:
        return None

    norm_a_t = torch.tensor(norm_a, dtype=mean_a.dtype, device=mean_a.device)
    norm_b_t = torch.tensor(norm_b, dtype=mean_b.dtype, device=mean_b.device)

    # Variance contribution from bucket A if ca >= 2
    var_a = 0.0
    if ca >= 2:
        total_sum_a = sum((chunk[0] for chunk in chunks_a), torch.zeros_like(mean_a))
        total_obs_a = sum(chunk[1] for chunk in chunks_a)
        pseudo_cosines_a: list[float] = []
        for chunk_grad, chunk_obs in chunks_a:
            lo_sum = total_sum_a - chunk_grad
            lo_obs = total_obs_a - chunk_obs
            if lo_obs <= 0:
                continue
            lo_mean = lo_sum / lo_obs if normalization == "mean_per_observation" else lo_sum
            lo_norm = torch.linalg.vector_norm(lo_mean)
            if float(lo_norm.item()) == 0.0:
                continue
            cos_lo = float((torch.dot(lo_mean, mean_b) / (lo_norm * norm_b_t)).item())
            pseudo_cosines_a.append(cos_lo)
        if len(pseudo_cosines_a) >= 2:
            cos_bar = sum(pseudo_cosines_a) / len(pseudo_cosines_a)
            k = len(pseudo_cosines_a)
            var_a = ((k - 1) / k) * sum((c - cos_bar) ** 2 for c in pseudo_cosines_a)

    # Variance contribution from bucket B if cb >= 2
    var_b = 0.0
    if cb >= 2:
        total_sum_b = sum((chunk[0] for chunk in chunks_b), torch.zeros_like(mean_b))
        total_obs_b = sum(chunk[1] for chunk in chunks_b)
        pseudo_cosines_b: list[float] = []
        for chunk_grad, chunk_obs in chunks_b:
            lo_sum = total_sum_b - chunk_grad
            lo_obs = total_obs_b - chunk_obs
            if lo_obs <= 0:
                continue
            lo_mean = lo_sum / lo_obs if normalization == "mean_per_observation" else lo_sum
            lo_norm = torch.linalg.vector_norm(lo_mean)
            if float(lo_norm.item()) == 0.0:
                continue
            cos_lo = float((torch.dot(mean_a, lo_mean) / (norm_a_t * lo_norm)).item())
            pseudo_cosines_b.append(cos_lo)
        if len(pseudo_cosines_b) >= 2:
            cos_bar = sum(pseudo_cosines_b) / len(pseudo_cosines_b)
            k = len(pseudo_cosines_b)
            var_b = ((k - 1) / k) * sum((c - cos_bar) ** 2 for c in pseudo_cosines_b)

    total_var = var_a + var_b
    return math.sqrt(total_var) if total_var >= 0.0 else 0.0


def compute_bucket_gradient_conflict_matrix(
    model: torch.nn.Module,
    bucket_batches: Mapping[str, Iterable[object]] | Sequence[tuple[str, Iterable[object]]],
    loss_fn: LossFunction,
    *,
    parameter_names: Sequence[str],
    normalization: str = "mean_per_observation",
    qat_semantics: str,
    sample_budget: int | None = None,
) -> GradientConflictMatrix:
    """Compute pairwise cosines and inner products of bucket-mean gradients [host].

    Parameters
    ----------
    model : torch.nn.Module
        Model under analysis; state, buffers, modes, and RNG are preserved.
    bucket_batches : Mapping or Sequence of (bucket_id, batches)
        Batches for each declared bucket. Batches can be empty (yielding null).
    loss_fn : Callable[[torch.nn.Module, object, str], torch.Tensor]
        Returns a 1D tensor of per-observation losses for one batch.
    parameter_names : Sequence[str]
        Non-empty unique ordered tuple of parameter names to differentiate against.
    normalization : {"mean_per_observation", "sum"}
        Gradient aggregation scheme. Defaults to "mean_per_observation".
    qat_semantics : str
        Explicit identifier for derivative semantics (e.g. "identity_ste_v1").
    sample_budget : int | None
        Maximum observation count per bucket; extra observations are truncated.
    """
    if normalization not in {"mean_per_observation", "sum"}:
        raise ValueError("normalization must be 'mean_per_observation' or 'sum'")
    if not isinstance(qat_semantics, str) or not qat_semantics.strip():
        raise ValueError("qat_semantics must explicitly name the derivative semantics")
    if sample_budget is not None and (not isinstance(sample_budget, int) or sample_budget <= 0):
        raise ValueError("sample_budget must be a positive integer or None")

    if isinstance(bucket_batches, Mapping):
        buckets_list = list(bucket_batches.items())
    else:
        buckets_list = list(bucket_batches)

    if not buckets_list:
        raise ValueError("bucket_batches must contain at least one bucket")

    bucket_ids_list = [str(bid) for bid, _ in buckets_list]
    if len(set(bucket_ids_list)) != len(bucket_ids_list):
        raise ValueError("bucket IDs must be unique")
    bucket_ids = tuple(bucket_ids_list)

    selected_names = tuple(parameter_names)
    parameters = _parameter_subset(model, selected_names)

    model_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    module_modes = {module: module.training for module in model.modules()}
    param_grads = {name: (param.grad.clone() if param.grad is not None else None)
                   for name, param in model.named_parameters()}
    rng_states = _capture_rng_states()

    bucket_chunk_data: dict[str, list[tuple[torch.Tensor, int]]] = {}
    bucket_obs_counts: dict[str, int] = {}

    try:
        with torch.inference_mode(False), torch.enable_grad():
            for bucket_id, batches in buckets_list:
                chunks, obs_count = _accumulate_bucket_chunks(
                    model,
                    batches,
                    loss_fn,
                    parameters,
                    sample_budget=sample_budget,
                    qat_semantics=qat_semantics,
                )
                bucket_chunk_data[bucket_id] = chunks
                bucket_obs_counts[bucket_id] = obs_count
    finally:
        with torch.no_grad():
            model.load_state_dict(model_state, strict=True)
        for module, was_training in module_modes.items():
            module.training = was_training
        for name, param in model.named_parameters():
            saved_g = param_grads.get(name)
            param.grad = saved_g.clone() if saved_g is not None else None
        _restore_rng_states(rng_states)

    bucket_stats: dict[str, BucketGradientStats] = {}
    bucket_mean_vectors: dict[str, torch.Tensor | None] = {}
    zero_gradient_buckets_list: list[str] = []
    empty_buckets_list: list[str] = []
    defined_buckets_list: list[str] = []

    for bucket_id in bucket_ids:
        chunks = bucket_chunk_data[bucket_id]
        obs_count = bucket_obs_counts[bucket_id]
        chunk_count = len(chunks)

        if obs_count == 0 or chunk_count == 0:
            bucket_stats[bucket_id] = BucketGradientStats(
                bucket_id=bucket_id,
                status="empty_bucket",
                observation_count=0,
                chunk_count=0,
                gradient_norm=None,
                norm_stderr=None,
                gradient_stderr=None,
                small_sample_uncertainty=True,
            )
            bucket_mean_vectors[bucket_id] = None
            empty_buckets_list.append(bucket_id)
            continue

        accumulated = sum((chunk[0] for chunk in chunks), torch.zeros_like(chunks[0][0]))
        mean_vector = accumulated / obs_count if normalization == "mean_per_observation" else accumulated
        norm_val = float(torch.linalg.vector_norm(mean_vector).item())

        norm_stderr = None
        grad_stderr = None
        if chunk_count >= 2:
            chunk_means = [chunk[0] / chunk[1] if normalization == "mean_per_observation" else chunk[0]
                           for chunk in chunks]
            chunk_norms = [float(torch.linalg.vector_norm(cm).item()) for cm in chunk_means]
            mean_chunk_norm = sum(chunk_norms) / chunk_count
            norm_var = sum((cn - mean_chunk_norm) ** 2 for cn in chunk_norms) / (chunk_count - 1)
            norm_stderr = math.sqrt(norm_var / chunk_count)

            cm_stacked = torch.stack(chunk_means)
            cm_mean = cm_stacked.mean(dim=0)
            grad_var = float((cm_stacked - cm_mean).square().sum(dim=1).sum().item()) / (chunk_count - 1)
            grad_stderr = math.sqrt(grad_var / chunk_count)

        small_sample = (obs_count < 10) or (chunk_count < 2)

        if norm_val == 0.0:
            status = "undefined_zero_norm"
            zero_gradient_buckets_list.append(bucket_id)
        else:
            status = "defined"
            defined_buckets_list.append(bucket_id)

        bucket_stats[bucket_id] = BucketGradientStats(
            bucket_id=bucket_id,
            status=status,
            observation_count=obs_count,
            chunk_count=chunk_count,
            gradient_norm=norm_val,
            norm_stderr=norm_stderr,
            gradient_stderr=grad_stderr,
            small_sample_uncertainty=small_sample,
        )
        bucket_mean_vectors[bucket_id] = mean_vector

    k = len(bucket_ids)
    cosine_matrix: list[list[float | None]] = [[None] * k for _ in range(k)]
    inner_product_matrix: list[list[float | None]] = [[None] * k for _ in range(k)]
    pairwise_conflicts: dict[tuple[str, str], PairwiseGradientConflict] = {}

    for i in range(k):
        bid_i = bucket_ids[i]
        stats_i = bucket_stats[bid_i]
        vec_i = bucket_mean_vectors[bid_i]

        for j in range(i, k):
            bid_j = bucket_ids[j]
            stats_j = bucket_stats[bid_j]
            vec_j = bucket_mean_vectors[bid_j]

            if stats_i.status == "empty_bucket" or stats_j.status == "empty_bucket":
                cosine_val = None
                inner_product_val = None
                status = "undefined_empty_bucket"
                conflict_cat = "undefined"
                cos_se = None
            elif stats_i.status == "undefined_zero_norm" or stats_j.status == "undefined_zero_norm":
                cosine_val = None
                inner_product_val = 0.0
                status = "undefined_zero_norm"
                conflict_cat = "undefined"
                cos_se = None
            else:
                assert vec_i is not None and vec_j is not None
                assert stats_i.gradient_norm is not None and stats_j.gradient_norm is not None
                if i == j:
                    cosine_val = 1.0
                    inner_product_val = stats_i.gradient_norm ** 2
                    status = "defined"
                    conflict_cat = "aligned"
                    cos_se = 0.0
                else:
                    dot_prod = float(torch.dot(vec_i, vec_j).item())
                    inner_product_val = dot_prod
                    denom = stats_i.gradient_norm * stats_j.gradient_norm
                    raw_cos = dot_prod / denom
                    cosine_val = max(-1.0, min(1.0, raw_cos))
                    status = "defined"
                    if cosine_val < -1e-7:
                        conflict_cat = "conflict"
                    elif cosine_val > 1e-7:
                        conflict_cat = "aligned"
                    else:
                        conflict_cat = "orthogonal"

                    chunks_i = bucket_chunk_data[bid_i]
                    chunks_j = bucket_chunk_data[bid_j]
                    cos_se = _jackknife_cosine_stderr(
                        chunks_i,
                        chunks_j,
                        vec_i,
                        vec_j,
                        stats_i.gradient_norm,
                        stats_j.gradient_norm,
                        normalization=normalization,
                    )

            cosine_matrix[i][j] = cosine_val
            cosine_matrix[j][i] = cosine_val
            inner_product_matrix[i][j] = inner_product_val
            inner_product_matrix[j][i] = inner_product_val

            pair_obj = PairwiseGradientConflict(
                bucket_a=bid_i,
                bucket_b=bid_j,
                cosine=cosine_val,
                inner_product=inner_product_val,
                status=status,
                conflict_category=conflict_cat,
                cosine_stderr=cos_se,
            )
            pairwise_conflicts[(bid_i, bid_j)] = pair_obj
            if i != j:
                reverse_pair_obj = PairwiseGradientConflict(
                    bucket_a=bid_j,
                    bucket_b=bid_i,
                    cosine=cosine_val,
                    inner_product=inner_product_val,
                    status=status,
                    conflict_category=conflict_cat,
                    cosine_stderr=cos_se,
                )
                pairwise_conflicts[(bid_j, bid_i)] = reverse_pair_obj

    return GradientConflictMatrix(
        bucket_ids=bucket_ids,
        parameter_names=selected_names,
        normalization=normalization,
        qat_semantics=qat_semantics,
        sample_budget=sample_budget,
        bucket_stats=bucket_stats,
        cosine_matrix=cosine_matrix,
        inner_product_matrix=inner_product_matrix,
        pairwise_conflicts=pairwise_conflicts,
        zero_gradient_buckets=tuple(zero_gradient_buckets_list),
        empty_buckets=tuple(empty_buckets_list),
        defined_buckets=tuple(defined_buckets_list),
    )


def _run_demo() -> int:
    """Run a small synthetic demonstration of the conflict matrix [host]."""
    class TwoParamLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
            self.w2 = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, 0] * self.w1 + x[:, 1] * self.w2

    def loss_fn(model: torch.nn.Module, batch: object, qat_semantics: str) -> torch.Tensor:
        assert qat_semantics == "identity_ste_v1"
        x, y = batch  # type: ignore[misc]
        preds = model(x)
        return (preds - y).square()

    model = TwoParamLinear()

    # Bucket A: grad on w1 = -2, w2 = 0
    # Bucket B: grad on w1 = 0, w2 = -2 (orthogonal to A)
    # Bucket C: grad on w1 = +2, w2 = 0 (opposed to A)
    # Bucket D: zero grad
    # Bucket E: empty bucket
    bucket_data = {
        "cat_add_d1": [
            (torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)),
            (torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)),
        ],
        "cat_sub_d1": [
            (torch.tensor([[0.0, 1.0]], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)),
        ],
        "cat_mul_d1": [
            (torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.tensor([-1.0], dtype=torch.float64)),
        ],
        "cat_zero": [
            (torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64)),
        ],
        "cat_empty": [],
    }

    result = compute_bucket_gradient_conflict_matrix(
        model,
        bucket_data,
        loss_fn,
        parameter_names=("w1", "w2"),
        normalization="mean_per_observation",
        qat_semantics="identity_ste_v1",
    )
    print(result.render_ascii_matrix())
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for bucket gradient conflict analysis [host]."""
    parser = argparse.ArgumentParser(
        description="R82: Bucket gradient conflict matrix for training diagnostics [host]."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a synthetic demonstration and print the formatted matrix [host].",
    )
    args = parser.parse_args(argv)

    if args.demo:
        return _run_demo()

    print("R82 Bucket gradient conflict matrix is a library API [host].")
    print("Call compute_bucket_gradient_conflict_matrix(...) from an authorized experiment,")
    print("or pass --demo to run a synthetic demonstration.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

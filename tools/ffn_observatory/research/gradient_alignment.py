"""Bounded-memory gradient alignment for declared development subsets.

The caller supplies development batches and the loss function, so protected
evaluation rows cannot enter implicitly. The scorer only uses ``autograd.grad``;
it never writes parameter gradients or steps an optimizer.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch

LossFunction = Callable[[torch.nn.Module, object, str], torch.Tensor]


@dataclass(frozen=True)
class GradientAlignment:
    """Alignment result; ``cosine`` is null when either gradient has zero norm."""

    cosine: float | None
    status: str
    reference_norm: float
    candidate_norm: float
    reference_observations: int
    candidate_observations: int
    parameter_names: tuple[str, ...]
    normalization: str
    qat_semantics: str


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


def _gradient_vector(
    model: torch.nn.Module,
    batches: Iterable[object],
    loss_fn: LossFunction,
    parameters: tuple[torch.nn.Parameter, ...],
    *,
    normalization: str,
    qat_semantics: str,
) -> tuple[torch.Tensor, int]:
    accumulator: torch.Tensor | None = None
    observations = 0
    for batch in batches:
        losses = loss_fn(model, batch, qat_semantics)
        if not isinstance(losses, torch.Tensor) or losses.ndim != 1 or losses.numel() == 0:
            raise ValueError("loss_fn must return a non-empty 1D tensor of per-observation losses")
        gradients = torch.autograd.grad(
            losses.sum(), parameters, allow_unused=True, retain_graph=False, create_graph=False
        )
        detached_parts = []
        for parameter, gradient in zip(parameters, gradients, strict=True):
            part = torch.zeros_like(parameter) if gradient is None else gradient.detach()
            detached_parts.append(part.reshape(-1))
        batch_gradient = torch.cat(detached_parts)
        if accumulator is None:
            accumulator = torch.zeros_like(batch_gradient)
        accumulator.add_(batch_gradient)
        observations += losses.numel()

    if accumulator is None:
        raise ValueError("gradient batches must contain at least one observation")
    if normalization == "mean_per_observation":
        accumulator.div_(observations)
    return accumulator, observations


def score_gradient_alignment(
    model: torch.nn.Module,
    reference_batches: Iterable[object],
    candidate_batches: Iterable[object],
    loss_fn: LossFunction,
    *,
    parameter_names: tuple[str, ...],
    normalization: str,
    qat_semantics: str,
) -> GradientAlignment:
    """Compare candidate gradients with a fixed failing-token development gradient.

    ``loss_fn(model, batch, qat_semantics)`` must return one loss per observation.
    ``normalization`` is ``mean_per_observation`` or ``sum``. QAT derivative
    semantics are explicit caller input (for example, a named STE definition).
    Only one batch graph and two parameter-sized accumulators are retained.
    """
    if normalization not in {"mean_per_observation", "sum"}:
        raise ValueError("normalization must be 'mean_per_observation' or 'sum'")
    if not isinstance(qat_semantics, str) or not qat_semantics.strip():
        raise ValueError("qat_semantics must explicitly name the derivative semantics")

    selected_names = tuple(parameter_names)
    parameters = _parameter_subset(model, selected_names)
    model_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    module_modes = {module: module.training for module in model.modules()}
    rng_states = _capture_rng_states()
    try:
        with torch.inference_mode(False), torch.enable_grad():
            reference, reference_count = _gradient_vector(
                model, reference_batches, loss_fn, parameters,
                normalization=normalization, qat_semantics=qat_semantics,
            )
            candidate, candidate_count = _gradient_vector(
                model, candidate_batches, loss_fn, parameters,
                normalization=normalization, qat_semantics=qat_semantics,
            )
    finally:
        with torch.no_grad():
            model.load_state_dict(model_state, strict=True)
        for module, was_training in module_modes.items():
            module.training = was_training
        _restore_rng_states(rng_states)

    reference_norm_tensor = torch.linalg.vector_norm(reference)
    candidate_norm_tensor = torch.linalg.vector_norm(candidate)
    reference_norm = float(reference_norm_tensor.item())
    candidate_norm = float(candidate_norm_tensor.item())
    if reference_norm == 0.0 or candidate_norm == 0.0:
        return GradientAlignment(
            cosine=None,
            status="undefined_zero_norm",
            reference_norm=reference_norm,
            candidate_norm=candidate_norm,
            reference_observations=reference_count,
            candidate_observations=candidate_count,
            parameter_names=selected_names,
            normalization=normalization,
            qat_semantics=qat_semantics,
        )
    cosine = float((torch.dot(reference, candidate) / (reference_norm_tensor * candidate_norm_tensor)).item())
    return GradientAlignment(
        cosine=cosine,
        status="defined",
        reference_norm=reference_norm,
        candidate_norm=candidate_norm,
        reference_observations=reference_count,
        candidate_observations=candidate_count,
        parameter_names=selected_names,
        normalization=normalization,
        qat_semantics=qat_semantics,
    )


def main() -> None:
    """Explain that this library API is intentionally not a standalone CLI."""
    raise SystemExit("gradient alignment is a library API; call score_gradient_alignment from an authorized experiment")


if __name__ == "__main__":
    main()

"""Gradient-times-embedding saliency in an isolated gradient-analysis context."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch


class UnsupportedSaliencyError(ValueError):
    """Raised when an adapter cannot provide meaningful input gradients."""


@dataclass(frozen=True)
class InputSaliency:
    target_margin: torch.Tensor
    embedding_gradients: torch.Tensor
    gradient_times_embedding: torch.Tensor
    derivative_semantics: str


@contextmanager
def gradient_analysis_context() -> Iterator[None]:
    """Temporarily disable inference mode and restore the caller's grad setting."""
    was_enabled = torch.is_grad_enabled()
    try:
        with torch.inference_mode(False), torch.enable_grad():
            yield
    finally:
        torch.set_grad_enabled(was_enabled)


def input_saliency(
    embedding_layer: torch.nn.Embedding,
    token_ids: torch.Tensor,
    target_margin_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    adapter_kind: str = "differentiable",
    qat_surrogate: bool = False,
) -> InputSaliency:
    """Differentiate a scalar declared margin w.r.t. token embeddings.

    The supplied callable receives a fresh embedding tensor and must return a
    scalar. No model parameters are updated; their gradients are cleared before
    and after use. ``adapter_kind='integer'`` is explicitly unsupported.
    """
    if adapter_kind == "integer":
        raise UnsupportedSaliencyError("integer adapter does not support input saliency")
    if adapter_kind not in {"differentiable", "qat"}:
        raise ValueError(f"unsupported adapter_kind: {adapter_kind}")
    if adapter_kind == "qat" and not qat_surrogate:
        raise ValueError("QAT saliency requires explicit qat_surrogate=True")
    if token_ids.dtype not in (torch.int32, torch.int64) or token_ids.numel() == 0:
        raise ValueError("token_ids must be a non-empty integer tensor")

    embedding_layer.zero_grad(set_to_none=True)
    try:
        with gradient_analysis_context():
            embeddings = embedding_layer(token_ids).detach().requires_grad_(True)
            margin = target_margin_fn(embeddings)
            if not isinstance(margin, torch.Tensor) or margin.numel() != 1:
                raise ValueError("target_margin_fn must return exactly one scalar tensor")
            gradients, = torch.autograd.grad(margin, embeddings, retain_graph=False)
            contribution = gradients * embeddings
            return InputSaliency(
                target_margin=margin.detach(),
                embedding_gradients=gradients.detach(),
                gradient_times_embedding=contribution.detach(),
                derivative_semantics="surrogate" if adapter_kind == "qat" else "autograd",
            )
    finally:
        embedding_layer.zero_grad(set_to_none=True)

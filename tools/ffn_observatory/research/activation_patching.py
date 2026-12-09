"""Aligned activation and real-head contribution patching with transactional cleanup."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

from tools.ffn_observatory.interventions import model_state_digest


class PatchError(RuntimeError):
    """An intervention could not be installed or safely recovered."""


@dataclass(frozen=True)
class PatchResult:
    baseline: torch.Tensor
    patched: torch.Tensor
    location: str
    alignment: str


_ACTIVE: set[int] = set()


@contextmanager
def activation_patch(
    model: nn.Module,
    module: nn.Module,
    donor_value: torch.Tensor,
    *,
    alignment: str = "same_positions",
) -> Iterator[None]:
    """Replace a recipient module's output with aligned donor values for one fresh forward."""
    if alignment != "same_positions":
        raise ValueError("only explicit same_positions alignment is supported")
    if not isinstance(donor_value, torch.Tensor):
        raise TypeError("donor_value must be a tensor")
    identity = id(model)
    if identity in _ACTIVE:
        raise PatchError("nested or incompatible interventions on one model are refused")
    before = model_state_digest(model)
    calls = 0

    def replace(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        if calls != 1:
            raise PatchError("patch site fired more than once; use a per-step recurrent adapter")
        if not isinstance(output, torch.Tensor) or output.shape != donor_value.shape:
            raise ValueError("donor and recipient activation shapes must match exactly")
        if output.dtype != donor_value.dtype:
            raise ValueError("donor and recipient activation dtypes must match")
        return donor_value.to(device=output.device)

    handle = None
    _ACTIVE.add(identity)
    try:
        handle = module.register_forward_hook(replace)
        yield
        if calls not in (0, 1):
            raise PatchError("patch site fired more than once")
    finally:
        if handle is not None:
            handle.remove()
        _ACTIVE.discard(identity)
        if model_state_digest(model) != before:
            raise PatchError("model state changed during intervention; discard and reload the model")


def patch_activations(
    model: nn.Module,
    module: nn.Module,
    donor_value: torch.Tensor,
    forward: Callable[[], torch.Tensor],
    *,
    alignment: str = "same_positions",
    location: str = "module_output",
) -> PatchResult:
    """Run recipient baseline and recompute its full downstream forward with donor activation."""
    if not location:
        raise ValueError("location must be nonempty")
    baseline = forward().detach().clone()
    with activation_patch(model, module, donor_value, alignment=alignment):
        patched = forward().detach().clone()
    return PatchResult(baseline, patched, location, alignment)


def attention_head_contributions(layer: nn.Module, values: torch.Tensor) -> torch.Tensor:
    """Return real attention head contributions before shared output projection.

    Stage3 SequenceCausalAttentionLayer has one kv_dim stream and no head split; it therefore
    exposes exactly one real contribution. Modules with explicit ``head_contributions`` may expose
    multiple heads, provided those contributions are summed into the input to ``o_proj``.
    """
    method = getattr(layer, "head_contributions", None)
    if callable(method):
        contributions = method(values)
        if not isinstance(contributions, torch.Tensor) or contributions.ndim != 4:
            raise ValueError("head_contributions must return [batch, time, heads, width]")
        return contributions
    from train.stage3_model import SequenceCausalAttentionLayer

    if not isinstance(layer, SequenceCausalAttentionLayer):
        raise TypeError("adapter does not expose real attention heads")
    q, k, v = layer.q_proj(values), layer.k_proj(values), layer.v_proj(values)
    if layer.qat:
        q = torch.clamp(torch.round(q * 64.0), -128.0, 127.0) / 64.0
        k = torch.clamp(torch.round(k * 64.0), -128.0, 127.0) / 64.0
        v = torch.clamp(torch.round(v * 64.0), -128.0, 127.0) / 64.0
    scores = torch.matmul(q, k.transpose(-2, -1)) / (layer.kv_dim ** 0.5)
    future = torch.triu(torch.ones(values.shape[1], values.shape[1], device=values.device, dtype=torch.bool), 1)
    weights = torch.softmax(scores.masked_fill(future.unsqueeze(0), float("-inf")), dim=-1)
    return torch.matmul(weights, v).unsqueeze(-2)


def patch_attention_head(
    model: nn.Module,
    layer: nn.Module,
    head_index: int,
    donor_contribution: torch.Tensor,
    forward: Callable[[], torch.Tensor],
) -> PatchResult:
    """Patch one real pre-projection contribution and rerun the downstream model.

    For the current single-stream Stage3 adapter, the contribution is the attention output
    immediately before the shared output projection and ``head_index`` must be zero.
    """
    if isinstance(head_index, bool) or head_index != 0:
        raise ValueError("current Stage3 attention exposes exactly one real head (index 0)")
    from train.stage3_model import SequenceCausalAttentionLayer

    if not isinstance(layer, SequenceCausalAttentionLayer):
        raise TypeError("adapter does not expose real attention heads")
    target = getattr(layer, "o_proj", None)
    if target is None:
        raise ValueError("attention adapter has no shared output projection")
    # Existing attention computation supplies the actual shared projection input. Swap its
    # entire single-head stream; hooking o_proj output would skip downstream recomputation.
    def replace_input(_module: nn.Module, inputs: tuple) -> tuple:
        current = inputs[0]
        if current.shape != donor_contribution.shape:
            raise ValueError("donor contribution shape must match the pre-projection tensor")
        if current.dtype != donor_contribution.dtype:
            raise ValueError("donor contribution dtype must match the pre-projection tensor")
        return (donor_contribution.to(current.device), *inputs[1:])

    baseline = forward().detach().clone()
    if id(model) in _ACTIVE:
        raise PatchError("nested or incompatible interventions on one model are refused")
    before = model_state_digest(model)
    _ACTIVE.add(id(model))
    handle = None
    try:
        handle = target.register_forward_pre_hook(replace_input)
        patched = forward().detach().clone()
    finally:
        if handle is not None:
            handle.remove()
        _ACTIVE.discard(id(model))
        if model_state_digest(model) != before:
            raise PatchError("model state changed during head patch; discard and reload the model")
    return PatchResult(baseline, patched, "attention_head:0/pre_o_proj", "same_positions")

"""Temporary, state-preserving interventions for FFN ablation experiments."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import torch
from torch import nn

InterventionKind = Literal["zero_neuron", "zero_hidden", "zero_branch", "force_routing"]


def model_state_digest(model: nn.Module) -> str:
    """Hash parameters and buffers without mutating or serializing a checkpoint."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        tensor = value.detach().contiguous().cpu()
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _replace_output(output: object, value: torch.Tensor) -> object:
    if isinstance(output, tuple):
        return (value, *output[1:])
    return value


@contextmanager
def intervention(
    model: nn.Module,
    ffn: nn.Module,
    *,
    bank_identifier: str,
    kind: InterventionKind,
    neuron_index: int | None = None,
    position_mask: torch.Tensor | None = None,
    expert_index: int | None = None,
) -> Iterator[None]:
    """Install one Stage3 FFN intervention; every installed hook is removed on all exits."""
    before = model_state_digest(model)
    parts = bank_identifier.split("/")
    if len(parts) != 2 or not parts[0].startswith("layer:"):
        raise ValueError(f"invalid bank_identifier {bank_identifier!r}")
    try:
        layer = int(parts[0][6:])
    except ValueError as exc:
        raise ValueError(f"invalid bank_identifier {bank_identifier!r}") from exc
    if layer < 0:
        raise ValueError("layer index must be nonnegative")
    bank = parts[1]
    routed = bank.startswith("routed:")
    anchor = bank == "anchor"
    dense = bank == "dense"
    if not (routed or anchor or dense):
        raise ValueError(f"invalid bank kind in {bank_identifier!r}")
    if routed:
        try:
            bank_expert = int(bank.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"invalid routed bank {bank!r}") from exc
        if bank_expert < 0 or (expert_index is not None and expert_index != bank_expert):
            raise ValueError("expert_index does not match bank_identifier")
    else:
        bank_expert = None
        if expert_index is not None:
            raise ValueError("expert_index is only valid for routed banks")
    if kind not in ("zero_neuron", "zero_hidden", "zero_branch", "force_routing"):
        raise ValueError(f"unsupported intervention kind {kind!r}")
    if kind in ("zero_neuron", "zero_hidden"):
        if neuron_index is None or isinstance(neuron_index, bool) or neuron_index < 0:
            raise ValueError("zero_neuron/zero_hidden require a nonnegative neuron_index")
        bank_width = int(getattr(ffn, "shared_anchor_units", 0)) if anchor else int(
            getattr(ffn, "routed_units", getattr(ffn, "hidden_size", 0))
        )
        if kind == "zero_neuron" and neuron_index >= bank_width:
            raise ValueError("neuron_index is outside the selected bank")
    elif neuron_index is not None:
        raise ValueError("neuron_index is only valid for neuron interventions")
    if kind == "force_routing" and (expert_index is None or expert_index < 0):
        raise ValueError("force_routing requires a nonnegative expert_index")
    if position_mask is not None and (not isinstance(position_mask, torch.Tensor) or position_mask.dtype != torch.bool):
        raise ValueError("position_mask must be a boolean tensor")

    handles: list[torch.utils.hooks.RemovableHandle] = []
    try:
        if kind == "force_routing":
            router = getattr(ffn, "router", None)
            if router is None or expert_index >= int(getattr(ffn, "expert_count", 0)):
                raise ValueError("force_routing target expert is unavailable")

            def route_hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> torch.Tensor:
                if output.ndim < 1:
                    raise ValueError("router output must have an expert dimension")
                forced = torch.full_like(output, torch.finfo(output.dtype).min)
                forced[..., expert_index] = torch.finfo(output.dtype).max
                return forced

            handles.append(router.register_forward_hook(route_hook))
        elif routed or anchor or dense:
            if routed:
                down = getattr(ffn, "down", None)
                if down is None or bank_expert >= len(down):
                    raise ValueError("routed bank is unavailable on this FFN")
                target = down[bank_expert]
            elif anchor:
                target = getattr(ffn, "anchor_down", None)
                if target is None:
                    raise ValueError("anchor bank is unavailable on this FFN")
            else:
                target = getattr(ffn, "down", None)
                if target is None:
                    raise ValueError("dense bank is unavailable on this FFN")
                target = target[0] if isinstance(target, (nn.ModuleList, list, tuple)) else target

            if kind in ("zero_neuron", "zero_hidden"):
                def zero_hidden(_module: nn.Module, inputs: tuple) -> tuple:
                    hidden = inputs[0]
                    if not isinstance(hidden, torch.Tensor) or neuron_index >= hidden.shape[-1]:
                        raise ValueError("neuron_index exceeds down-projection input width")
                    changed = hidden.clone()
                    if position_mask is None:
                        changed[..., neuron_index] = 0
                    else:
                        if tuple(position_mask.shape) != tuple(hidden.shape[:-1]):
                            raise ValueError("position_mask shape must match hidden leading dimensions")
                        changed[..., neuron_index] = torch.where(position_mask.to(hidden.device), 0, changed[..., neuron_index])
                    return (changed, *inputs[1:])

                handles.append(target.register_forward_pre_hook(zero_hidden))
            elif kind == "zero_branch":
                def zero_branch(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> torch.Tensor:
                    if position_mask is None:
                        return torch.zeros_like(output)
                    if tuple(position_mask.shape) != tuple(output.shape[:-1]):
                        raise ValueError("position_mask shape must match branch output leading dimensions")
                    return torch.where(position_mask.to(output.device).unsqueeze(-1), torch.zeros_like(output), output)

                handles.append(target.register_forward_hook(zero_branch))
            else:
                raise ValueError(f"{kind!r} is not supported for this target")
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()
        if model_state_digest(model) != before:
            raise RuntimeError("model parameters or buffers changed during intervention")

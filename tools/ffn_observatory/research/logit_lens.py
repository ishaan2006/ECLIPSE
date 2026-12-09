"""R11 diagnostic logit lens over real Stage 3 residual snapshots.

Each snapshot is passed through the model's declared final RMSNorm and output head.
These intermediate values are untrained diagnostic projections, not model predictions.
The final snapshot is checked against raw model logits before the optional copy boost.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from tools.ffn_observatory.research.component_capture import (
    DEFAULT_TRACE_BYTE_BUDGET,
    ComponentRegistry,
    component_capture,
)


class LogitLensError(ValueError):
    """The requested lens cannot produce a trustworthy declared-head comparison."""


@dataclass(frozen=True)
class LensSnapshot:
    site_id: str
    logits: torch.Tensor
    is_final: bool
    interpretation: str


@dataclass(frozen=True)
class LogitLensReport:
    snapshots: tuple[LensSnapshot, ...]
    final_logits: torch.Tensor
    pre_copy_logits: torch.Tensor
    max_abs_final_error: float


def _apply_declared_head(registry: ComponentRegistry, normalized: torch.Tensor) -> torch.Tensor:
    head = registry.head
    if head.class_head is not None and head.token_head is not None:
        classes = head.class_head(normalized)
        tokens = head.token_head(normalized).reshape(*normalized.shape[:-1], 32, 32)
        return (classes.unsqueeze(-1) + tokens).reshape(*normalized.shape[:-1], 1024)
    if head.dense_head is None:
        raise LogitLensError("component registry has no complete declared output head")
    return head.dense_head(normalized)



def _apply_final_norm_without_capture_hook(registry: ComponentRegistry, residual: torch.Tensor) -> torch.Tensor:
    """Apply the declared norm without firing component_capture's single final-state hook again."""
    norm = registry.head.final_norm
    normalized_shape = norm.normalized_shape
    return torch.nn.functional.rms_norm(residual, normalized_shape, norm.weight, norm.eps)

def _pre_copy_logits(registry: ComponentRegistry, normalized: torch.Tensor) -> torch.Tensor:
    """Compute raw head logits only; the copy operator is explicitly excluded."""
    return _apply_declared_head(registry, normalized)


def logit_lens(
    model: nn.Module,
    registry: ComponentRegistry,
    token_ids: torch.Tensor,
    *,
    byte_budget: int = DEFAULT_TRACE_BYTE_BUDGET,
    atol: float = 1e-6,
) -> LogitLensReport:
    """Project each actual layer residual through final norm/head and verify the last against pre-copy logits."""
    if not isinstance(token_ids, torch.Tensor) or token_ids.ndim != 2 or token_ids.dtype not in (
        torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
    ):
        raise ValueError("token_ids must be a rank-2 integer tensor [batch, sequence]")
    if token_ids.numel() == 0:
        raise ValueError("token_ids must contain at least one token")
    if atol < 0:
        raise ValueError("atol must be non-negative")
    from train.stage3_model import Stage3LanguageModel

    if not isinstance(model, Stage3LanguageModel):
        raise LogitLensError(f"unsupported model type {type(model).__name__}; expected Stage3LanguageModel")
    if registry.architecture_id != "stage3-sequence-residual-v1":
        raise LogitLensError(f"unsupported component architecture {registry.architecture_id!r}")

    layer_sites = [f"layer:{i}/ffn" for i in range(model.config.num_layers)]
    for site_id in layer_sites:
        registry.require(site_id)
    snapshot_values: list[tuple[str, torch.Tensor]] = []
    handles = []
    original_forward = model.forward

    def save_boundary(site_id: str):
        def hook(_module, _inputs, output):
            if not isinstance(output, torch.Tensor):
                raise LogitLensError(f"snapshot site {site_id!r} returned a non-tensor")
            snapshot_values.append((site_id, output.detach().clone()))
        return hook

    # The FFN module returns the exact residual at each complete Stage 3 layer boundary.
    for site_id in layer_sites:
        layer_index = int(site_id.split(":", 1)[1].split("/", 1)[0])
        handles.append(registry.sites[site_id].module.register_forward_hook(save_boundary(f"layer:{layer_index}")))
    try:
        with component_capture(
            model,
            registry,
            site_ids=registry.capturable_site_ids(),
            byte_budget=byte_budget,
        ) as trace:
            # Capture actual logits from one and only one ordinary forward pass.
            logits = original_forward(token_ids)
            if trace.final_residual is None or trace.final_norm_output is None:
                raise LogitLensError("final norm did not emit its residual and normalized state")
            if len(snapshot_values) != model.config.num_layers:
                raise LogitLensError(
                    f"expected {model.config.num_layers} layer snapshots, captured {len(snapshot_values)}"
                )
            raw_final = _pre_copy_logits(registry, trace.final_norm_output)
            if model.config.use_copy_operator:
                presence = torch.clamp(
                    torch.cumsum(torch.nn.functional.one_hot(token_ids.long(), num_classes=model.config.vocab_size)
                                 .to(trace.final_norm_output.dtype), dim=1), 0.0, 1.0
                )
                copy_boost = torch.sigmoid(registry.head.copy_gate(trace.final_norm_output))
                copy_boost = copy_boost * registry.head.copy_operator_scalar * presence
                expected_logits = raw_final + copy_boost
            else:
                expected_logits = raw_final
            if not torch.allclose(logits, expected_logits, rtol=0.0, atol=atol):
                raise LogitLensError("declared raw head plus copy boost does not reproduce model output")
            final_error = float((raw_final - logits).abs().max())
            snapshots = [
                LensSnapshot(
                    site_id="embedding",
                    logits=_pre_copy_logits(registry, _apply_final_norm_without_capture_hook(registry, trace.require("embedding"))),
                    is_final=False,
                    interpretation="diagnostic lens projection; not an actual model prediction",
                )
            ]
            for site_id, residual in snapshot_values:
                projected = _pre_copy_logits(registry, _apply_final_norm_without_capture_hook(registry, residual))
                snapshots.append(LensSnapshot(
                    site_id=site_id,
                    logits=projected,
                    is_final=(site_id == f"layer:{model.config.num_layers - 1}"),
                    interpretation=("pre-copy final logits" if site_id == f"layer:{model.config.num_layers - 1}"
                                    else "diagnostic lens projection; not an actual model prediction"),
                ))
            if not torch.equal(snapshots[-1].logits, raw_final) and not torch.allclose(
                snapshots[-1].logits, raw_final, rtol=0.0, atol=atol
            ):
                raise LogitLensError("last residual snapshot does not reproduce pre-copy final logits")
            return LogitLensReport(tuple(snapshots), logits.detach().clone(), raw_final.detach().clone(), final_error)
    finally:
        for handle in reversed(handles):
            handle.remove()

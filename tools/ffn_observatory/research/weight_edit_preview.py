"""R29: in-memory Stage 3 INT8 weight-edit preview. [host]

Stage 3 weights use signed symmetric codes [-127, 127], torch.round's ties-to-even
rule, and the frozen per-tensor multiplier 2**shift. This module never mutates
the supplied checkpoint mapping or source checkpoint file.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class TensorEditPreview:
    name: str
    shift: int
    changed_code_count: int
    parameter_code_count: int
    changed_code_fraction: float | None
    clipping_count: int
    decoded_delta_norm: float
    cosine_alignment: float | None
    retained_projection: float | None
    codes: torch.Tensor
    decoded_delta: torch.Tensor


@dataclass(frozen=True)
class WeightEditPreview:
    source_checkpoint_sha256: str
    source_checkpoint_sha256_after: str
    frozen_shifts: dict[str, int]
    tensors: dict[str, TensorEditPreview]


def checkpoint_sha256(path: str | Path) -> str:
    """Hash source bytes without loading or modifying the checkpoint."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_tensor(name: str, tensor: torch.Tensor, reference: torch.Tensor) -> None:
    if not isinstance(tensor, torch.Tensor) or not isinstance(reference, torch.Tensor):
        raise TypeError(f"edit and source for {name!r} must be tensors")
    if tensor.shape != reference.shape:
        raise ValueError(f"edit shape for {name!r} is {tuple(tensor.shape)}, expected {tuple(reference.shape)}")
    if tensor.device.type != "cpu" or reference.device.type != "cpu":
        raise ValueError("R29 preview requires CPU tensors; move inputs explicitly before preview")
    if not tensor.is_floating_point() or not reference.is_floating_point():
        raise TypeError(f"edit and source for {name!r} must be floating point")
    if not torch.isfinite(tensor).all() or not torch.isfinite(reference).all():
        raise ValueError(f"edit and source for {name!r} must contain only finite values")


def preview_weight_edits(
    source_state: Mapping[str, torch.Tensor],
    proposed_deltas: Mapping[str, torch.Tensor],
    frozen_shifts: Mapping[str, int],
    *,
    checkpoint_path: str | Path | None = None,
) -> WeightEditPreview:
    """Quantize deltas with frozen Stage 3 shifts and report decoded edit metrics.

    Proposed edits are full-precision additive deltas. The report measures the
    quantized delta ``round(delta * 2**shift) / 2**shift``; it does not write the
    candidate into ``source_state``. All shift keys must correspond exactly to
    edit keys so that absent (undefined) shifts cannot be confused with shift 0.
    """
    if not isinstance(source_state, Mapping) or not isinstance(proposed_deltas, Mapping):
        raise TypeError("source_state and proposed_deltas must be mappings")
    if not proposed_deltas:
        raise ValueError("at least one proposed delta is required")
    if set(proposed_deltas) != set(frozen_shifts):
        raise ValueError("frozen_shifts must define exactly one shift for each proposed delta")
    if not set(proposed_deltas).issubset(source_state):
        raise ValueError(f"source state missing edited tensors: {sorted(set(proposed_deltas) - set(source_state))}")

    before = checkpoint_sha256(checkpoint_path) if checkpoint_path is not None else None
    reports: dict[str, TensorEditPreview] = {}
    shifts: dict[str, int] = {}
    for name in sorted(proposed_deltas):
        delta = proposed_deltas[name].detach()
        source = source_state[name].detach()
        _validate_tensor(name, delta, source)
        shift = frozen_shifts[name]
        if type(shift) is not int or not 0 <= shift <= 14:
            raise ValueError(f"shift for {name!r} must be an integer in [0, 14]")
        scale = float(1 << shift)
        scaled = delta.to(torch.float64) * scale
        rounded = torch.round(scaled)
        clipping = (rounded < -127) | (rounded > 127)
        codes = rounded.clamp(-127, 127).to(torch.int8)
        decoded = codes.to(torch.float64) / scale
        changed = codes != 0
        changed_count = int(changed.sum().item())
        element_count = codes.numel()
        requested_norm = float(torch.linalg.vector_norm(delta.to(torch.float64)))
        decoded_norm = float(torch.linalg.vector_norm(decoded))
        if requested_norm == 0.0:
            cosine = projection = None
        elif decoded_norm == 0.0:
            cosine, projection = 0.0, 0.0
        else:
            requested = delta.to(torch.float64).reshape(-1)
            decoded_flat = decoded.reshape(-1)
            dot = float(torch.dot(requested, decoded_flat))
            cosine = dot / (requested_norm * decoded_norm)
            projection = dot / requested_norm
        reports[name] = TensorEditPreview(
            name=name,
            shift=shift,
            changed_code_count=changed_count,
            parameter_code_count=element_count,
            changed_code_fraction=changed_count / element_count if element_count else None,
            clipping_count=int(clipping.sum().item()),
            decoded_delta_norm=decoded_norm,
            cosine_alignment=cosine,
            retained_projection=projection,
            codes=codes.clone(),
            decoded_delta=decoded.clone(),
        )
        shifts[name] = shift
    after = checkpoint_sha256(checkpoint_path) if checkpoint_path is not None else before
    if before is not None and before != after:
        raise RuntimeError("source checkpoint bytes changed during read-only weight-edit preview")
    return WeightEditPreview(before or "", after or "", shifts, reports)

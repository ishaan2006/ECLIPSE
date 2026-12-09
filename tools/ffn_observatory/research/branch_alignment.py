"""Branch alignment matrix (F92 / R92) [host].

Cosine similarity between two branches' weights, in the decoded float units the caller passes in (no implicit
dequantization here). Global cosine uses all tensors flattened together. Per-layer cosine is per tensor name. A zero
norm gives None (undefined), never 0. Shift and buffer compatibility are reported. Cosine is a screening heuristic:
soup_ready is always False, because only an actual evaluation can make a soup ready.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch


class IncompatibleBranchError(ValueError):
    """Branches with different parameter keys or shapes cannot be compared directly."""


@dataclass(frozen=True)
class AlignmentReport:
    global_cosine: float | None
    per_layer_cosine: dict[str, float | None]
    shift_compatible: bool
    buffers_compatible: bool
    soup_ready: bool


def _cosine(first: torch.Tensor, second: torch.Tensor) -> float | None:
    first_flat = first.detach().to(torch.float64).reshape(-1)
    second_flat = second.detach().to(torch.float64).reshape(-1)
    first_norm = float(torch.linalg.vector_norm(first_flat))
    second_norm = float(torch.linalg.vector_norm(second_flat))
    if first_norm == 0.0 or second_norm == 0.0:
        return None
    return float(torch.dot(first_flat, second_flat)) / (first_norm * second_norm)


def align_branches(
    branch_a: Mapping[str, torch.Tensor],
    branch_b: Mapping[str, torch.Tensor],
    *,
    frozen_shifts_a: Mapping[str, int],
    frozen_shifts_b: Mapping[str, int],
    buffer_keys: set[str] | None = None,
) -> AlignmentReport:
    if set(branch_a) != set(branch_b):
        raise IncompatibleBranchError(
            f"branches have different parameter keys: {sorted(set(branch_a) ^ set(branch_b))[:5]}")
    for name in branch_a:
        if branch_a[name].shape != branch_b[name].shape:
            raise IncompatibleBranchError(f"tensor {name} has shape {tuple(branch_a[name].shape)} vs "
                                          f"{tuple(branch_b[name].shape)}")
    buffer_names = set(buffer_keys or ())
    buffers_compatible = all(torch.equal(branch_a[name], branch_b[name]) for name in buffer_names)
    parameter_names = [name for name in branch_a if name not in buffer_names]
    per_layer = {name: _cosine(branch_a[name], branch_b[name]) for name in parameter_names}
    global_a = torch.cat([branch_a[name].detach().to(torch.float64).reshape(-1) for name in parameter_names])
    global_b = torch.cat([branch_b[name].detach().to(torch.float64).reshape(-1) for name in parameter_names])
    return AlignmentReport(
        global_cosine=_cosine(global_a, global_b),
        per_layer_cosine=per_layer,
        shift_compatible=dict(frozen_shifts_a) == dict(frozen_shifts_b),
        buffers_compatible=buffers_compatible,
        soup_ready=False,
    )

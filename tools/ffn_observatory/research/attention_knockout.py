"""R15 source-score masking with stable softmax recomputation.

Scores have explicit ``[..., query, source]`` axes. A knockout mask selects source
positions to remove (optionally scoped by layer/head/query); survivor probabilities
are recomputed from the scores. The functional operation never mutates caller data.
For integrations that temporarily need in-place score edits,
``temporary_source_score_mask`` restores every score even when its body raises.

When a row has no permissible source, callers must choose ``all_masked_policy``:
``error`` raises, while ``zero_output`` returns an all-zero probability row and
labels those rows in the result. Zero output is an explicit policy, not softmax.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor

ATTENTION_KNOCKOUT_VERSION = "attention-knockout-v1"
ALL_MASKED_POLICIES = frozenset({"error", "zero_output"})


@dataclass(frozen=True)
class KnockoutResult:
    probabilities: Tensor
    masked_scores: Tensor
    all_masked_rows: Tensor
    all_masked_policy: str
    layer_index: int | None
    head_index: int | None
    query_index: int | None


def _validate_scores_and_mask(scores: Tensor, source_mask: Tensor) -> tuple[Tensor, Tensor]:
    if not isinstance(scores, Tensor) or scores.ndim < 1 or not scores.is_floating_point():
        raise ValueError("scores must be a floating-point tensor with a source dimension")
    mask = torch.as_tensor(source_mask, device=scores.device)
    if mask.dtype != torch.bool:
        raise ValueError("source_mask must contain booleans")
    try:
        mask = torch.broadcast_to(mask, scores.shape)
    except RuntimeError as error:
        raise ValueError(f"source_mask shape {tuple(mask.shape)} is not broadcastable to scores {tuple(scores.shape)}") from error
    if not torch.isfinite(scores).all():
        raise ValueError("scores must be finite before source knockout")
    return scores, mask


def knockout_source_scores(
    scores: Tensor,
    source_mask: Tensor,
    *,
    all_masked_policy: str = "error",
    layer_index: int | None = None,
    head_index: int | None = None,
    query_index: int | None = None,
) -> KnockoutResult:
    """Mask true source positions, then recompute normalized softmax probabilities.

    ``source_mask`` is True for positions to exclude. The final dimension is source;
    all leading dimensions (including layer/head/query when present) are retained.
    For numerical stability the row maximum is subtracted before exponentiation.
    """
    scores, mask = _validate_scores_and_mask(scores, source_mask)
    if all_masked_policy not in ALL_MASKED_POLICIES:
        raise ValueError(f"all_masked_policy must be one of {sorted(ALL_MASKED_POLICIES)}")
    if scores.shape[-1] == 0:
        raise ValueError("scores must contain at least one source position")

    all_masked_rows = mask.all(dim=-1)
    if all_masked_policy == "error" and torch.any(all_masked_rows):
        rows = int(all_masked_rows.sum().item())
        raise ValueError(f"knockout masks every source in {rows} row(s); select all_masked_policy='zero_output' explicitly")

    masked_scores = scores.masked_fill(mask, -torch.inf)
    # Substitute a finite row for explicitly permitted all-masked rows before softmax.
    safe_scores = torch.where(all_masked_rows.unsqueeze(-1), torch.zeros_like(masked_scores), masked_scores)
    probabilities = torch.softmax(safe_scores, dim=-1).masked_fill(mask, 0.0)
    probabilities = torch.where(all_masked_rows.unsqueeze(-1), torch.zeros_like(probabilities), probabilities)
    return KnockoutResult(
        probabilities=probabilities,
        masked_scores=masked_scores,
        all_masked_rows=all_masked_rows,
        all_masked_policy=all_masked_policy,
        layer_index=layer_index,
        head_index=head_index,
        query_index=query_index,
    )


@contextmanager
def temporary_source_score_mask(scores: Tensor, source_mask: Tensor) -> Iterator[Tensor]:
    """Temporarily write ``-inf`` at masked positions and restore scores in all cases."""
    scores, mask = _validate_scores_and_mask(scores, source_mask)
    original = scores.clone()
    try:
        scores.masked_fill_(mask, -torch.inf)
        yield scores
    finally:
        scores.copy_(original)

"""E045 pointer-style digit copy head for text inside `<calc>` [host]."""
from __future__ import annotations

import math

import torch
from torch import nn

CALC_OPEN_ID = 6
CALC_CLOSE_ID = 7


def compute_inside_calc_mask_and_open_index(token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (is_inside_calc [B,T] bool, most_recent_open_index [B,T] long, -1 if none).

    Position t is inside when the most recent `<calc>` at or before t is later than the most recent
    `</calc>` at or before t, so the `</calc>` input position itself is outside.
    """
    if token_ids.ndim != 2:
        raise ValueError(f"token_ids must be [batch, time], got shape {tuple(token_ids.shape)}")
    positions = torch.arange(token_ids.shape[1], device=token_ids.device).expand_as(token_ids)
    minus_one = torch.full_like(positions, -1)
    open_index = torch.cummax(torch.where(token_ids == CALC_OPEN_ID, positions, minus_one), dim=1).values
    close_index = torch.cummax(torch.where(token_ids == CALC_CLOSE_ID, positions, minus_one), dim=1).values
    return open_index > close_index, open_index


class DigitPointerHead(nn.Module):
    """Boost the digit token that followed a context resembling the current one.

    Source key at position j is the hidden state before token j+1; the copied token is `token_ids[j+1]`.
    Only digit tokens before the most recent `<calc>` are sources. `uniform_scores=True` is the control:
    the same learned gate and scale with no source selection (set-membership boost).
    """

    def __init__(self, width: int, digit_token_mask: torch.Tensor, pointer_dim: int = 64,
                 uniform_scores: bool = False) -> None:
        super().__init__()
        if digit_token_mask.ndim != 1 or digit_token_mask.dtype != torch.bool:
            raise ValueError("digit_token_mask must be a 1-D bool tensor over the vocabulary")
        self.pointer_dim = pointer_dim
        self.uniform_scores = uniform_scores
        self.query_projection = nn.Linear(width, pointer_dim, bias=False)
        self.key_projection = nn.Linear(width, pointer_dim, bias=False)
        self.gate_projection = nn.Linear(width, 1)
        self.log_boost_scale = nn.Parameter(torch.tensor(math.log(4.0)))
        self.register_buffer("digit_token_mask", digit_token_mask.clone())

    def forward(self, token_ids: torch.Tensor, hidden: torch.Tensor, base_logits: torch.Tensor) -> torch.Tensor:
        batch, time = token_ids.shape
        if hidden.shape[:2] != (batch, time) or base_logits.shape[:2] != (batch, time):
            raise ValueError("hidden and base_logits must align with token_ids on [batch, time]")
        inside, open_index = compute_inside_calc_mask_and_open_index(token_ids)
        source_token = torch.cat([token_ids[:, 1:], token_ids.new_full((batch, 1), -1)], dim=1)  # token after key j
        source_is_digit = (source_token >= 0) & self.digit_token_mask[source_token.clamp_min(0)]
        key_position = torch.arange(time, device=token_ids.device)
        # allowed[b, t, j]: the copied token (position j+1) is a digit strictly before the open at t.
        allowed = source_is_digit[:, None, :] & ((key_position[None, None, :] + 1) < open_index[:, :, None]) & inside[:, :, None]
        if self.uniform_scores:
            scores = torch.zeros(batch, time, time, device=hidden.device, dtype=hidden.dtype)
        else:
            scores = torch.matmul(self.query_projection(hidden), self.key_projection(hidden).transpose(1, 2))
            scores = scores / math.sqrt(self.pointer_dim)
        scores = scores.masked_fill(~allowed, float("-inf"))
        has_source = allowed.any(dim=-1, keepdim=True)
        weights = torch.softmax(scores.masked_fill(~has_source, 0.0), dim=-1) * allowed.to(scores.dtype)
        boost = torch.zeros_like(base_logits).scatter_add(
            -1, source_token.clamp_min(0)[:, None, :].expand(batch, time, time), weights)
        gate = torch.sigmoid(self.gate_projection(hidden))
        applied = (inside & has_source.squeeze(-1)).to(base_logits.dtype)[..., None]
        return base_logits + applied * gate * torch.exp(self.log_boost_scale) * boost


class PointerStudent(nn.Module):
    """Frozen student plus pointer head. Exposes `forward(ids) -> logits` for the shared evaluators."""

    def __init__(self, student: nn.Module, head: DigitPointerHead) -> None:
        super().__init__()
        self.student = student
        self.head = head

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        captured: dict[str, torch.Tensor] = {}
        handle = self.student.final_norm.register_forward_hook(lambda module, inputs, output: captured.update(h=output))
        try:
            base_logits = self.student(token_ids)
        finally:
            handle.remove()
        return self.head(token_ids, captured["h"], base_logits)

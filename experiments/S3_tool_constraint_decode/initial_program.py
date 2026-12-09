"""Seed token-selection & constant-gating policy for Stage 3 tool spans."""
from __future__ import annotations

from collections.abc import Sequence

from reference.stage3_tool_constraint import (
    TOOL_CONSTANT_NUMBERS,
    ToolSpanConstraint,
    collect_context_number_literals,
)


# EVOLVE-BLOCK-START
def allowed_numbers_for_context(context_text: str) -> tuple[str, ...]:
    """Return allowed number literals for a tool span given context_text."""
    context_nums = collect_context_number_literals(context_text)
    return tuple(dict.fromkeys((*context_nums, *TOOL_CONSTANT_NUMBERS)))


def select_next_token(
    constraint: ToolSpanConstraint,
    logits: Sequence[float],
    context_text: str,
    pieces: Sequence[str],
) -> int:
    """Choose the next token ID from constraint.allowed_token_ids() given model logits."""
    allowed = constraint.allowed_token_ids()
    if not allowed:
        raise ValueError("no allowed tokens")
    return max(allowed, key=lambda tid: (float(logits[tid]), -tid))
# EVOLVE-BLOCK-END

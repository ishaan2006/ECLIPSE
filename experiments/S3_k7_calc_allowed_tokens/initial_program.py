"""Seed for S3-K7: Fast allowed-token list during <calc> / tool spans."""
from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reference.stage3_tool_constraint import (
    ToolSpanConstraint,
)

# EVOLVE-BLOCK-START


def build_global_tables(pieces: Sequence[str]) -> dict:
    """Precompute global tables / character trie over the 1,024 vocabulary pieces."""
    return {"pieces": list(pieces)}


class FastToolSpanConstraint:
    """Drop-in fast replacement for ToolSpanConstraint.allowed_token_ids() and advance()."""

    def __init__(self, context_text: str, pieces: Sequence[str], tables: dict) -> None:
        self._inner = ToolSpanConstraint(context_text, pieces)

    def allowed_token_ids(self) -> list[int]:
        """Return sorted list of allowed token IDs at the current grammar state."""
        return self._inner.allowed_token_ids()

    def advance(self, token_id: int) -> None:
        """Advance state by one allowed token_id."""
        self._inner.advance(token_id)


# EVOLVE-BLOCK-END

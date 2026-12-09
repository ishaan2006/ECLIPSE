"""Seed for S3-K7: Fast allowed-token list during <calc> / tool spans."""
from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reference.stage3_tool_constraint import (
    CALC_CLOSE_TOKEN_ID,
    FIRST_ORDINARY_TOKEN_ID,
    SPAN_CHARACTERS,
    ToolSpanGrammar,
    allowed_numbers_for_context,
    piece_text,
)

# EVOLVE-BLOCK-START


def build_global_tables(pieces: Sequence[str]) -> dict:
    """Precompute candidate token ids, their texts, and a character trie over them."""
    pieces = list(pieces)
    texts: dict[int, str] = {}
    root: list = [{}, []]  # node = [children dict char -> node, token ids ending here]
    for token_id in range(FIRST_ORDINARY_TOKEN_ID, len(pieces)):
        text = piece_text(pieces[token_id])
        if text and set(text) <= SPAN_CHARACTERS:
            texts[token_id] = text
            node = root
            for character in text:
                child = node[0].get(character)
                if child is None:
                    child = [{}, []]
                    node[0][character] = child
                node = child
            node[1].append(token_id)
    return {"pieces": pieces, "texts": texts, "root": root, "cache": {}}


def _grammar_state_key(grammar: ToolSpanGrammar) -> tuple:
    return (
        grammar.phase, grammar.head, grammar.leading_space, grammar.tool,
        grammar.expect_operand, grammar.last_unary, grammar.literal,
        grammar.identifier, grammar.pending_function,
        tuple(tuple(frame) for frame in grammar.frames),
        grammar.equations, grammar.has_equals,
    )


class FastToolSpanConstraint:
    """Drop-in fast replacement for ToolSpanConstraint.allowed_token_ids() and advance()."""

    def __init__(self, context_text: str, pieces: Sequence[str], tables: dict) -> None:
        self.context_text = context_text
        self._tables = tables
        self._numbers = allowed_numbers_for_context(context_text)
        self._numbers_key = frozenset(self._numbers)
        self.grammar = ToolSpanGrammar(self._numbers)
        self.text = ""

    def _compute_allowed(self) -> list[int]:
        allowed: list[int] = []
        if self.grammar.is_complete():
            allowed.append(CALC_CLOSE_TOKEN_ID)
        stack = [(self._tables["root"], self.grammar)]
        while stack:
            node, grammar = stack.pop()
            for character, child in node[0].items():
                trial = grammar.copy()
                if not trial.feed(character):
                    continue
                if child[1]:
                    allowed.extend(child[1])
                if child[0]:
                    stack.append((child, trial))
        allowed = sorted(set(allowed))
        return allowed

    def allowed_token_ids(self) -> list[int]:
        """Return sorted list of allowed token IDs at the current grammar state."""
        key = (self._numbers_key, _grammar_state_key(self.grammar))
        cache = self._tables["cache"]
        cached = cache.get(key)
        if cached is None:
            cached = cache[key] = self._compute_allowed()
        return list(cached)

    def advance(self, token_id: int) -> None:
        """Advance state by one allowed token_id."""
        token_id = int(token_id)
        if token_id == CALC_CLOSE_TOKEN_ID:
            if not self.grammar.is_complete():
                raise ValueError(f"token {token_id} is not allowed after {self.text!r}")
            return
        text = self._tables["texts"].get(token_id)
        if text is None:
            raise ValueError(f"token {token_id} is not allowed after {self.text!r}")
        trial = self.grammar.copy()
        if not trial.feed_text(text):
            raise ValueError(f"token {token_id} is not allowed after {self.text!r}")
        self.grammar = trial
        self.text += text


# EVOLVE-BLOCK-END

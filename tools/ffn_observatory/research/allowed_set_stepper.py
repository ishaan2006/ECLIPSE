"""F57 / R57: inspect a single constrained decoding decision.

This is an audit view over O25's token predicate. It does not decode rows or
consult a gold expression. Inputs are one prompt, one already-identified
parser state, a token-piece map, and caller-supplied raw scores.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from tools.ffn_observatory.research.constrained_decoding import (
    _advance,
    allowed_numbers,
    token_allowed,
)


def inspect_step(
    *,
    prompt: str,
    constants: Iterable[str],
    state: tuple[str, ...],
    pieces: Mapping[int, str],
    raw_scores: Iterable[float],
    position: int | None = None,
    row_id: str | None = None,
    decode_mode: str = "unspecified",
    parser_state: str | None = None,
) -> dict:
    """Return full allowed-set evidence and the greedy constrained choice.

    Score vectors are aligned by token ID. Stable tie handling matches O25.
    Fallback is taken only when O25 would find no allowed token.
    """
    scores = np.asarray(list(raw_scores), dtype=np.float64)
    if scores.ndim != 1 or not len(scores):
        raise ValueError("raw_scores must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(scores)):
        raise ValueError("raw_scores must be finite")
    if any(token_id < 0 or token_id >= len(scores) for token_id in pieces):
        raise ValueError("piece token IDs must index raw_scores")

    prompt_set = allowed_numbers(prompt)
    constant_set = frozenset(constants)
    combined = allowed_numbers(prompt, constant_set)
    order = np.argsort(-scores, kind="stable")
    raw_top = int(order[0])
    allowed_ids = [int(token_id) for token_id in order
                   if token_id in pieces and token_allowed(state, pieces[token_id], combined)]
    fallback = not allowed_ids
    chosen = raw_top if fallback else allowed_ids[0]
    masked_scores = [float(scores[token_id]) if token_id in allowed_ids else None
                     for token_id in range(len(scores))]
    next_state, valid = _advance(state[0], pieces.get(chosen, ""), combined)
    if not fallback and not valid:  # Defensive parity guard against predicate drift.
        raise AssertionError("chosen allowed token failed the O25 state transition")

    # Determine real parser state
    if parser_state is not None:
        current_parser_state = str(parser_state)
    elif len(state) >= 2 and isinstance(state[1], str) and state[1]:
        current_parser_state = state[1]
    elif state[0]:
        current_parser_state = "in_number"
    elif position == 0:
        current_parser_state = "at_start"
    else:
        current_parser_state = "after_operator"

    chosen_text = pieces.get(chosen, "")
    if chosen_text == "</calc>":
        next_parser_state = "outside_calc"
    elif next_state != "":
        next_parser_state = "in_number"
    elif chosen_text in ("+", "-", "*", "/", "%"):
        next_parser_state = "after_operator"
    elif chosen_text == "(":
        next_parser_state = "after_open_bracket"
    elif chosen_text == ")":
        next_parser_state = "after_close_bracket"
    else:
        next_parser_state = "after_operator" if not next_state else "in_number"

    return {
        "feature": "F57",
        "constraint_version": "constrained-calc-v1",
        "position": position,
        "row_id": row_id,
        "decode_mode": decode_mode,
        "S": sorted(prompt_set),
        "C": sorted(constant_set),
        "union": sorted(combined),
        "prompt_numbers_S": sorted(prompt_set),
        "constants_C": sorted(constant_set),
        "allowed_numbers_union": sorted(combined),
        "parser_state": current_parser_state,
        "next_parser_state": next_parser_state,
        "current_numeric_prefix": state[0],
        "allowed_token_ids": allowed_ids,
        "allowed_tokens": [{"id": token_id, "text": pieces[token_id]} for token_id in allowed_ids],
        "raw_top_choice": {"id": raw_top, "text": pieces.get(raw_top, "")},
        "chosen_token": {"id": chosen, "text": pieces.get(chosen, "")},
        "raw_scores": [float(value) for value in scores],
        "masked_scores": masked_scores,
        "outcome": "fallback_unconstrained" if fallback else "constrained",
        "fallback_reason": "no allowed token for the current state" if fallback else None,
        "next_numeric_prefix": next_state,
    }


def worked_example_traces() -> dict[str, list[dict]]:
    """Hand-checkable F57 transitions from the E039 plan's two examples."""
    digits = {i: str(i) for i in range(10)}
    pieces = {**digits, 10: "+", 11: "</calc>"}

    def trace(prompt: str, expression: str) -> list[dict]:
        prefix = ""
        result = []
        for position, char in enumerate(expression):
            token_id = int(char) if char.isdigit() else 10 if char == "+" else 11
            scores = np.zeros(12)
            scores[token_id] = 10.0
            # Make a disallowed digit top-ranked on the "66 apples" example;
            # the selected token must still follow the hand-checked allowed set.
            if prompt == "i have 66 apples and get 34 more" and prefix == "66" and char == "+":
                scores[6] = 11.0
            step = inspect_step(prompt=prompt, constants=(), state=(prefix,), pieces=pieces,
                                raw_scores=scores, position=position, decode_mode="worked-example")
            result.append(step)
            if step["outcome"] == "fallback_unconstrained":
                break
            if char.isdigit():
                prefix += char
            elif char == "+" or char == " ":
                prefix = ""
        return result

    return {
        "351 plus 905": trace("what is 351 plus 905", "351+905</calc>"),
        "66 apples": trace("i have 66 apples and get 34 more", "66+34</calc>"),
    }

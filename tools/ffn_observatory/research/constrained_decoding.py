"""Constrained <calc> decoding simulator (O25 / R25). Host-side; the model is supplied by the caller as logits.

Inside a <calc> span, a number may only be typed if its digits remain a prefix of an allowed number, and a number may end
(by an operator, a space, or the closing tag) only when it is itself allowed. Operators and parentheses stay allowed.
Letters and other characters are refused inside the span. Outside the span decoding is unconstrained.

The allowed set comes from the prompt's numbers and an explicit constants list. It never comes from gold.
If no token is allowed at a step, the step falls back to the unconstrained argmax and the fallback is logged with the
position, state, candidate set (empty), and reason. Fallback rate is a separate measurement (R58), not computed here.
Effectiveness is not measured here: that needs the model on selection rows (E039), which requires confirmation.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping

import numpy as np

CONSTRAINT_VERSION = "constrained-calc-v1"
OPERATOR_CHARACTERS = frozenset("+-*/%()")
CLOSE_TAG = "</calc>"
OPEN_TAG = "<calc>"
_NUMBER = re.compile(r"\d+")


def prompt_numbers(prompt_text: str) -> frozenset[str]:
    return frozenset(_NUMBER.findall(prompt_text))


def allowed_numbers(prompt_text: str, constants: Iterable[str] = ()) -> frozenset[str]:
    """Prompt numbers plus an explicit constants list. Constants must be digit strings."""
    constant_set = frozenset(constants)
    if any(not re.fullmatch(r"\d+", value) for value in constant_set):
        raise ValueError("constants must be digit strings")
    return prompt_numbers(prompt_text) | constant_set


def _advance(current: str, text: str, allowed: frozenset[str]) -> tuple[str, bool]:
    """Consume one token's text inside the span. Returns (new current digits, valid). Validity is the R25 rule."""
    if text == CLOSE_TAG:
        return "", current == "" or current in allowed
    digits = current
    for character in text:
        if character.isdigit():
            candidate = digits + character
            if not any(value.startswith(candidate) for value in allowed):
                return digits, False
            digits = candidate
        elif character in OPERATOR_CHARACTERS or character == " ":
            if digits and digits not in allowed:
                return digits, False
            digits = ""
        else:
            return digits, False
    return digits, True


def token_allowed(state: tuple[str], token_text: str, allowed: frozenset[str]) -> bool:
    """state is (digits of the current number,) inside the span."""
    _, valid = _advance(state[0], token_text, allowed)
    return valid


def constrained_step(logits: np.ndarray, *, pieces: Mapping[int, str], state: tuple[str],
                     allowed: frozenset[str], position: int | None = None) -> tuple[int, dict]:
    """Best allowed token by logit, or the logged unconstrained fallback when no token is allowed."""
    scores = np.asarray(logits, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    chosen = int(order[0])
    if not allowed:
        # Spec R25: an empty allowed set triggers the unconstrained fallback, whatever the operators would allow.
        return chosen, {
            "outcome": "fallback_unconstrained",
            "position": position,
            "state": state[0],
            "allowed_candidates": [],
            "chosen": chosen,
            "reason": "allowed number set is empty: no allowed token for the current state",
        }
    for token in order:
        token = int(token)
        if token_allowed(state, pieces.get(token, ""), allowed):
            return token, {"outcome": "constrained", "position": position, "chosen": token, "state": state[0]}
    return chosen, {
        "outcome": "fallback_unconstrained",
        "position": position,
        "state": state[0],
        "allowed_candidates": [],
        "chosen": chosen,
        "reason": "no allowed token for the current state",
    }


def constrained_greedy(logits_fn: Callable[[int, list[int]], np.ndarray], *, pieces: Mapping[int, str],
                       allowed: frozenset[str], max_steps: int, end_token: int) -> dict:
    """Greedy decoding with the constraint inside <calc> spans. logits_fn(step, tokens_so_far) returns one logit row."""
    tokens: list[int] = []
    inside = False
    current = ""
    fallbacks: list[dict] = []
    for step in range(max_steps):
        logits = logits_fn(step, list(tokens))
        if inside:
            token, outcome = constrained_step(logits, pieces=pieces, state=(current,), allowed=allowed, position=step)
            if outcome["outcome"] != "constrained":
                fallbacks.append(outcome)
        else:
            token = int(np.argmax(logits))
        tokens.append(token)
        if token == end_token:
            break
        text = pieces.get(token, "")
        if not inside and text == OPEN_TAG:
            inside, current = True, ""
        elif inside and text == CLOSE_TAG:
            inside, current = False, ""
        elif inside:
            current, _ = _advance(current, text, allowed)
    return {"tokens": tokens, "fallbacks": fallbacks, "constraint_version": CONSTRAINT_VERSION}

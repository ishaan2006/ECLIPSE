"""Iteration 1: context-gated unit constants + whole-number prefix extension bonus."""
from __future__ import annotations

import re
from collections.abc import Sequence

from reference.stage3_calc_constraint import CALC_CLOSE_TOKEN_ID
from reference.stage3_tool_constraint import (
    ToolSpanConstraint,
    collect_context_number_literals,
    piece_text,
)

_ALGEBRA_CONSTANTS = tuple(str(n) for n in range(11)) + ("0.5",)
_UNIT_CONSTANT_TRIGGERS: dict[str, tuple[str, ...]] = {
    "12": ("inch", "inches", "in", "foot", "feet", "ft", "dozen", "year", "years", "month", "months"),
    "60": ("second", "seconds", "sec", "minute", "minutes", "min", "hour", "hours", "hr"),
    "24": ("hour", "hours", "hr", "day", "days"),
    "365": ("day", "days", "year", "years"),
    "5280": ("mile", "miles", "mi", "foot", "feet", "ft"),
    "1000": ("meter", "meters", "kilometer", "kilometers", "km", "gram", "grams", "kg", "liter", "liters", "ml"),
    "100": ("centimeter", "centimeters", "cm", "meter", "meters", "percent", "%", "dollar", "cents"),
    "16": ("ounce", "ounces", "oz", "pound", "pounds", "lb", "lbs"),
    "36": ("inch", "inches", "yard", "yards", "yd"),
    "168": ("hour", "hours", "week", "weeks"),
    "3600": ("second", "seconds", "hour", "hours"),
}
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


# EVOLVE-BLOCK-START
def allowed_numbers_for_context(context_text: str) -> tuple[str, ...]:
    context_nums = collect_context_number_literals(context_text)
    words = set(re.findall(r"[a-z%]+", context_text.lower()))
    unit_nums = [
        num for num, triggers in _UNIT_CONSTANT_TRIGGERS.items()
        if any(trigger in words for trigger in triggers)
    ]
    return tuple(dict.fromkeys((*context_nums, *_ALGEBRA_CONSTANTS, *unit_nums)))


def select_next_token(
    constraint: ToolSpanConstraint,
    logits: Sequence[float],
    context_text: str,
    pieces: Sequence[str],
) -> int:
    allowed = constraint.allowed_token_ids()
    if not allowed:
        raise ValueError("no allowed tokens")

    lit = constraint.grammar.literal
    if lit is not None:
        whole_context_nums = set(_NUMBER_RE.findall(context_text))
        longer_context = [n for n in whole_context_nums if len(n) > len(lit) and n.startswith(lit)]
        if longer_context and lit not in whole_context_nums:
            def score(tid: int) -> tuple[float, int]:
                txt = piece_text(pieces[tid])
                bonus = 5.0 if (
                    tid != CALC_CLOSE_TOKEN_ID
                    and all(c.isdigit() or c == "." for c in txt)
                    and any(n.startswith(lit + txt) for n in longer_context)
                ) else 0.0
                return (float(logits[tid]) + bonus, -tid)
            return max(allowed, key=score)

    return max(allowed, key=lambda tid: (float(logits[tid]), -tid))
# EVOLVE-BLOCK-END

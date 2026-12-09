"""Iteration 2: extend prefix-extension bonus to active unit constants and track already-used context numbers."""
from __future__ import annotations

import re
from collections import Counter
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
def _triggered_unit_constants(context_text: str) -> list[str]:
    words = set(re.findall(r"[a-z%]+", context_text.lower()))
    return [
        num for num, triggers in _UNIT_CONSTANT_TRIGGERS.items()
        if any(trigger in words for trigger in triggers)
    ]


def allowed_numbers_for_context(context_text: str) -> tuple[str, ...]:
    context_nums = collect_context_number_literals(context_text)
    unit_nums = _triggered_unit_constants(context_text)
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
        whole_context_list = _NUMBER_RE.findall(context_text)
        used_counts = Counter(_NUMBER_RE.findall(constraint.text))
        unused_context = [n for n in whole_context_list if used_counts[n] < whole_context_list.count(n)]
        unit_nums = _triggered_unit_constants(context_text)

        target_pool = set(unused_context) | set(unit_nums)
        longer_targets = [n for n in target_pool if len(n) > len(lit) and n.startswith(lit)]

        # Extend if current literal is NOT an unused standalone context number,
        # or if it is a strict prefix of an unused longer context number / triggered unit constant
        # and not itself an expected standalone prompt number.
        if longer_targets and lit not in unused_context:
            def score(tid: int) -> tuple[float, int]:
                txt = piece_text(pieces[tid])
                bonus = 6.0 if (
                    tid != CALC_CLOSE_TOKEN_ID
                    and all(c.isdigit() or c == "." for c in txt)
                    and any(n.startswith(lit + txt) for n in longer_targets)
                ) else 0.0
                return (float(logits[tid]) + bonus, -tid)
            return max(allowed, key=score)

    return max(allowed, key=lambda tid: (float(logits[tid]), -tid))
# EVOLVE-BLOCK-END

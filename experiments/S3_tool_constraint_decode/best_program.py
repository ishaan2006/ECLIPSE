"""Iteration 5: keep 6.0 extension bonus from iter3 + exclude ^exponent from both used-counts and extension."""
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
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_USED_OPERAND_RE = re.compile(r"(?<!\^)\b\d+(?:\.\d+)?\b")


# EVOLVE-BLOCK-START
def _triggered_unit_constants(context_text: str) -> list[str]:
    words = set(re.findall(r"[a-z%]+", context_text.lower()))
    triggered: list[str] = []
    if words & {"inch", "inches", "foot", "feet", "ft", "dozen", "month", "months"}:
        triggered.append("12")
    if words & {"second", "seconds", "sec", "minute", "minutes", "min"}:
        triggered.append("60")
    if (words & {"hour", "hours", "hr"}) and (words & {"day", "days"}):
        triggered.append("24")
    if (words & {"day", "days"}) and (words & {"year", "years"}):
        triggered.append("365")
    if words & {"mile", "miles", "mi"}:
        triggered.append("5280")
    if words & {"kilometer", "kilometers", "km", "kilogram", "kilograms", "kg", "ml", "milliliter", "milliliters"}:
        triggered.append("1000")
    if words & {"centimeter", "centimeters", "cm", "percent", "%", "cent", "cents"}:
        triggered.append("100")
    if words & {"ounce", "ounces", "oz", "pound", "pounds", "lb", "lbs"}:
        triggered.append("16")
    if words & {"yard", "yards", "yd"}:
        triggered.append("36")
    if (words & {"hour", "hours", "hr"}) and (words & {"week", "weeks"}):
        triggered.append("168")
    if (words & {"second", "seconds", "sec"}) and (words & {"hour", "hours", "hr"}):
        triggered.append("3600")
    if words & {"half", "halved"}:
        triggered.append("0.5")
    return triggered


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
    # Do not extend an exponent after '^' (e.g. x^2 should stay 2, not extend to 24).
    if lit is not None and not constraint.text.endswith("^" + lit):
        operand_text = constraint.text
        if constraint.grammar.tool != "calc":
            # An active algebra literal can still match an unused input.
            operand_text = operand_text[:-len(lit)]
        unused_context = (
            Counter(_NUMBER_RE.findall(context_text))
            - Counter(_USED_OPERAND_RE.findall(operand_text))
        )
        unit_nums = _triggered_unit_constants(context_text)

        target_pool = set(unused_context) | set(unit_nums)
        longer_targets = [n for n in target_pool if len(n) > len(lit) and n.startswith(lit)]

        if longer_targets and lit not in unused_context and lit not in unit_nums:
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

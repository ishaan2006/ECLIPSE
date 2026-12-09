"""F70/R70 slot-token rewrite preview. This is a diagnostic, never a tokenizer edit.

The caller supplies an explicit operand-slot assignment and the runtime resolution grammar.
The small default grammar replaces exact integer literals by <n1>, <n2>, ... in first-occurrence
order. Unsupported expressions and ambiguous assignments are reported, not guessed.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from reference.stage3_calc_evaluator import evaluate_expression

NUMBER = re.compile(r"(?<![\w.])-?\d+(?![\w.])")


def preview_slot_rewrite(
    text: str,
    *,
    encode_length: Callable[[str], int],
    slot_tokens: Sequence[str] = ("<n1>", "<n2>"),
    overhead_tokens: int = 0,
    extra_numbers: Sequence[str] = (),
    ambiguous: bool = False,
    supported: bool = True,
) -> dict[str, Any]:
    """Preview replacement of repeated literal operands; all lengths include explicit injection overhead."""
    if overhead_tokens < 0:
        raise ValueError("overhead_tokens must be non-negative")
    if len(set(slot_tokens)) != len(slot_tokens) or any(not token for token in slot_tokens):
        raise ValueError("slot_tokens must be unique non-empty strings")
    literals = [m.group(0) for m in NUMBER.finditer(text)]
    unique = list(dict.fromkeys(literals))
    assignment = {number: slot_tokens[i] for i, number in enumerate(unique[:len(slot_tokens)])}
    unsupported = not supported or len(unique) > len(slot_tokens)
    rewritten = NUMBER.sub(lambda m: assignment.get(m.group(0), m.group(0)), text)
    status = "unsupported" if unsupported else ("review" if ambiguous else "resolvable")
    original_length = _tokenizer_length(encode_length, text)
    rewrite_length = _tokenizer_length(encode_length, rewritten) + overhead_tokens
    original_value = rewritten_value = None
    if not unsupported:
        try:
            original_value = int(evaluate_expression(text))
            resolved = rewritten
            for number, slot in assignment.items():
                resolved = resolved.replace(slot, number)
            rewritten_value = int(evaluate_expression(resolved))
        except (ValueError, TypeError, SyntaxError):
            status = "unsupported"
    return {
        "original": text, "rewrite": rewritten, "assignment": assignment,
        "constants": [x for x in unique if x not in assignment],
        "repeated_values": sorted({x for x in unique if literals.count(x) > 1}),
        "extra_mentioned_numbers": list(extra_numbers), "ambiguous": bool(ambiguous),
        "status": status, "original_token_length": original_length,
        "rewrite_token_length_including_overhead": rewrite_length,
        "token_savings": original_length - rewrite_length,
        "original_value": original_value, "rewritten_value": rewritten_value,
        "round_trip": status == "resolvable" and original_value == rewritten_value,
        "label": "[host]",
    }


def preview_operand_slots(
    expression: str, operands: Mapping[str, str], *, encode_length: Callable[[str], int],
    slot_tokens: Sequence[str] = ("<n1>", "<n2>"), overhead_tokens: int = 0,
) -> dict[str, Any]:
    """Explicit expression operand -> source value mapping; repeated source values share a slot."""
    if not operands or any(not re.fullmatch(r"-?\d+", value) for value in operands.values()):
        return preview_slot_rewrite(expression, encode_length=encode_length, slot_tokens=slot_tokens,
                                    overhead_tokens=overhead_tokens, supported=False)
    # Use first-occurrence expression values, only if every literal has exactly one declared value.
    literals = [m.group(0) for m in NUMBER.finditer(expression)]
    declared = set(operands.values())
    if any(value not in declared for value in literals):
        return preview_slot_rewrite(expression, encode_length=encode_length, slot_tokens=slot_tokens,
                                    overhead_tokens=overhead_tokens, supported=False)
    ambiguous_values = {value for value in literals if sum(source == value for source in operands.values()) > 1}
    row = preview_slot_rewrite(expression, encode_length=encode_length, slot_tokens=slot_tokens,
                               overhead_tokens=overhead_tokens, ambiguous=bool(ambiguous_values))
    row["ambiguous_sources"] = sorted(ambiguous_values)
    return row


def _tokenizer_length(encode_length: Callable[[str], int], text: str) -> int:
    """Use the supplied real encoder and reject lengths that cannot be tokenizer counts."""
    value = encode_length(text)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("encode_length must return a non-negative integer token count")
    return value

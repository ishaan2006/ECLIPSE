"""Per-row lexical and semantic ambiguity diagnostics (R73).

This module reports evidence only. It never changes correctness or selects one
operand source when several are plausible.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

from tools.ffn_observatory.research.copy_alignment import align_expression_digits

AMBIGUITY_VERSION = "ambiguity-flags-v1"
_DIGITS = re.compile(r"\d+")


def flag_row_ambiguity(
    row: Mapping,
    *,
    declared_constants: Iterable[str] = (),
) -> dict:
    """Flag repeated digits/values, shared-prefix operand candidates, and source-less constants.

    Expected row fields are ``row_id``, ``prompt`` and ``expression``. Optional
    ``operand_mentions`` may list semantic operand references (for example two
    expressions or parsed alternatives); multiple entries are flagged without
    assuming that lexical appearance proves semantic use. If R63's approved
    template aligns, its statuses are included as supporting evidence.
    """
    row_id, prompt, expression = row.get("row_id"), row.get("prompt"), row.get("expression")
    if not isinstance(row_id, str) or not row_id:
        raise ValueError("row_id must be a non-empty string")
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    if not isinstance(expression, str) or not expression:
        raise ValueError("expression must be a non-empty string")
    constants = tuple(declared_constants)
    if any(not isinstance(value, str) or not value.isdigit() for value in constants):
        raise ValueError("declared constants must be digit strings")

    prompt_runs = [(match.group(), match.start(), match.end()) for match in _DIGITS.finditer(prompt)]
    expr_runs = [match.group() for match in _DIGITS.finditer(expression)]
    prompt_values = Counter(value for value, _, _ in prompt_runs)
    expr_values = Counter(expr_runs)
    repeated_digits = sorted(digit for digit, count in Counter(c for c in expression if c.isdigit()).items() if count > 1)
    shared_prefixes = sorted({
        shorter for shorter, _, _ in prompt_runs
        if any(longer.startswith(shorter) and longer != shorter for longer, _, _ in prompt_runs)
    })
    multiple_mentions = sorted(value for value in set(expr_runs) if prompt_values[value] > 1)
    source_less_constants = sorted(value for value in set(constants) if prompt_values[value] == 0 and value in expr_runs)
    operand_mentions = row.get("operand_mentions")
    if operand_mentions is not None and (not isinstance(operand_mentions, Sequence) or isinstance(operand_mentions, str)):
        raise ValueError("operand_mentions must be a sequence when supplied")
    semantic_ambiguity = len(operand_mentions) > 1 if operand_mentions is not None else None

    alignment = None
    try:
        aligned = align_expression_digits(
            expression=expression, prompt_text=prompt, declared_constants=frozenset(constants)
        )
        alignment = {
            "version": aligned.version,
            "status": "unavailable" if aligned.status == "unapproved_template" else aligned.status,
            "digit_statuses": [digit.status for digit in aligned.digits],
            "ambiguous_digit_indices": [
                digit.expression_literal_index for digit in aligned.digits if digit.status == "ambiguous"
            ],
        }
    except ValueError:
        # An unsupported expression/template is explicitly unavailable; lexical checks remain useful.
        alignment = {"version": None, "status": "unavailable", "digit_statuses": [], "ambiguous_digit_indices": []}

    return {
        "schema": AMBIGUITY_VERSION,
        "row_id": row_id,
        "lexical": {
            "repeated_digits": repeated_digits,
            "repeated_numeric_values": {value: count for value, count in sorted(expr_values.items()) if count > 1},
            "multiple_plausible_operand_mentions": multiple_mentions,
            "shared_prefix_values": shared_prefixes,
            "source_less_declared_constants": source_less_constants,
        },
        "semantic": {
            "multiple_operand_references": semantic_ambiguity,
            "operand_reference_count": None if operand_mentions is None else len(operand_mentions),
            "resolution": "unavailable" if alignment["status"] == "unavailable" else "reported_by_copy_alignment",
            "copy_alignment": alignment,
        },
    }


def flag_rows_ambiguity(rows: Sequence[Mapping], *, declared_constants: Iterable[str] = ()) -> list[dict]:
    """Flag rows, rejecting duplicate identities so reports remain joinable."""
    result = []
    seen = set()
    for row in rows:
        report = flag_row_ambiguity(row, declared_constants=declared_constants)
        if report["row_id"] in seen:
            raise ValueError(f"duplicate row_id: {report['row_id']!r}")
        seen.add(report["row_id"])
        result.append(report)
    return result

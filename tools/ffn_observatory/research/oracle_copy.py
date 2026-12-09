"""Oracle-copy ceiling (O26 / R26): substitute gold numeric literals positionally; the model keeps the structure.

Diagnostic only. Gold is used because this is an explicit oracle, not deployable inference.
Alignment: the i-th digit run of the produced expression is replaced by the i-th digit run of the gold expression, only
when both have the same number of digit runs. Operators, parentheses, and spacing are never changed. A different
literal count is reported as unaligned and nothing is substituted. Only one variant is offered (positional, v1); a
span-replacement variant is not implemented.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from reference.stage3_calc_evaluator import CalcRangeError, CalcSyntaxError, evaluate_expression
from tools.ffn_observatory.research.classify import classify_expression_pair, parse_expression_tree

ORACLE_VERSION = "oracle-copy-positional-v1"
_CALC_SPAN = re.compile(r"<calc>(.*?)</calc>", re.DOTALL)
_DIGIT_RUN = re.compile(r"\d+")


@dataclass(frozen=True)
class OracleResult:
    status: str
    expression: str | None
    version: str = ORACLE_VERSION


def extract_calc_expression(text: str) -> str | None:
    """The first <calc>EXPR</calc> span in a reply, or None."""
    match = _CALC_SPAN.search(text)
    return match.group(1) if match else None


def numeric_literal_spans(expression: str) -> list[tuple[str, int, int]]:
    """(digits, start, end) for each digit run, in order. A leading minus sign is not part of the literal."""
    return [(m.group(0), m.start(), m.end()) for m in _DIGIT_RUN.finditer(expression)]


def _valid(expression: str) -> bool:
    try:
        evaluate_expression(expression)
        return True
    except CalcSyntaxError:
        return False
    except CalcRangeError:
        return parse_expression_tree(expression) is not None


def oracle_expression(*, gold: str | None, produced: str) -> OracleResult:
    if gold is None:
        return OracleResult("gold_missing", None)
    if parse_expression_tree(gold) is None or not _valid(gold):
        return OracleResult("gold_unparsable", None)
    if not _valid(produced):
        return OracleResult("produced_syntax_invalid", None)
    gold_literals = numeric_literal_spans(gold)
    produced_literals = numeric_literal_spans(produced)
    if len(gold_literals) != len(produced_literals):
        return OracleResult("unaligned_literal_count", produced)
    if [digits for digits, _, _ in gold_literals] == [digits for digits, _, _ in produced_literals]:
        return OracleResult("no_change", produced)
    rebuilt = produced
    # replace from the right so earlier offsets stay valid
    for (gold_digits, _, _), (_, start, end) in reversed(list(zip(gold_literals, produced_literals, strict=True))):
        rebuilt = rebuilt[:start] + gold_digits + rebuilt[end:]
    return OracleResult("substituted", rebuilt)


def oracle_verdict(*, gold: str, produced: str, gold_result: str) -> dict:
    """Oracle result, its numerical correctness against the gold result, and the failure class that remains."""
    result = oracle_expression(gold=gold, produced=produced)
    if result.expression is None:
        remaining_class = "syntax" if result.status == "produced_syntax_invalid" else None
        return {"oracle_status": result.status, "oracle_expression": None, "oracle_numerically_correct": None,
                "remaining_failure_class": remaining_class, "oracle_version": ORACLE_VERSION}
    try:
        value = str(evaluate_expression(result.expression))
    except (CalcSyntaxError, CalcRangeError):
        value = "ERR"
    correct = value == gold_result
    remaining = None if correct else classify_expression_pair(gold=gold, produced=result.expression).primary
    return {"oracle_status": result.status, "oracle_expression": result.expression,
            "oracle_numerically_correct": correct, "remaining_failure_class": remaining,
            "oracle_version": ORACLE_VERSION}

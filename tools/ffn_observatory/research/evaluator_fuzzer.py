"""F88 evaluator fuzzer: compare the <calc> evaluator with an independent bounded oracle.

The oracle is a separate implementation (ASCII lexer, shunting-yard to postfix, Python int arithmetic with
Fraction-based C truncating division). It never calls eval(). Expressions are generated from a bounded random tree
(depth limit) and optionally mutated; the length is capped and the campaign has a case limit and a time limit.

Syntax versus range: the evaluator can raise a range error while it is still reading the expression, before it
reaches a later syntax error. For an expression the grammar accepts, the evaluator must return the value or raise a
range error, and must never raise a syntax error. For an expression the grammar rejects, either error is acceptable.

Candidates are matched by exception class name (CalcSyntaxError, CalcRangeError), so a copied or mutated evaluator
module can be tested without importing the reference's exception classes.

All numbers are [host] measurements of the fuzzer itself. Nothing here runs a model.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

SIGNED_24_MINIMUM = -(1 << 23)
SIGNED_24_MAXIMUM = (1 << 23) - 1
MAXIMUM_LITERAL_DIGITS = 7
ASCII_WHITESPACE = " \t\n\r\f\v"
BINARY_PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2, "%": 2}
UNARY_MINUS_PRECEDENCE = 3

CATEGORY_VALUE = "value"
CATEGORY_RANGE = "range"
CATEGORY_SYNTAX_OR_RANGE = "syntax_or_range"

MUTATION_ALPHABET = "0123456789+-*/%() "
LITERAL_BOUNDARY_VALUES = ("0", "1", "2", "7", "8", "9", "10", "99", "8388607", "8388608", "9999999", "0000007")
MUTATION_PROBABILITY = 0.5
RANDOM_STRING_PROBABILITY = 0.1
DEFAULT_MAXIMUM_EXPRESSION_CHARACTERS = 200
SHRINK_EVALUATION_LIMIT = 2000


class _GrammarError(Exception):
    """The oracle's grammar rejects the expression."""


class _RangeViolation(Exception):
    """The grammar accepts the expression but an intermediate or literal leaves the signed 24-bit range."""


# ---------------------------------------------------------------------------
# Oracle
# ---------------------------------------------------------------------------


def _tokenize(expression: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    index = 0
    while index < len(expression):
        character = expression[index]
        if character in ASCII_WHITESPACE:
            index += 1
        elif "0" <= character <= "9":
            end = index
            while end < len(expression) and "0" <= expression[end] <= "9":
                end += 1
            tokens.append(("digits", expression[index:end]))
            index = end
        elif character in "+-*/%()":
            tokens.append((character, character))
            index += 1
        else:
            raise _GrammarError(f"unsupported character at offset {index}")
    return tokens


def _to_postfix(tokens: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Shunting-yard conversion. Output items: (tag, text)."""
    output: list[tuple[str, str]] = []
    stack: list[tuple[str, str]] = []  # (tag, symbol) with tags paren, unary_minus, binary
    expecting_operand = True
    index = 0
    while index < len(tokens):
        kind, text = tokens[index]
        if kind == "digits":
            if not expecting_operand:
                raise _GrammarError("number where an operator was expected")
            output.append(("literal", text))
            expecting_operand = False
        elif kind == "(":
            if not expecting_operand:
                raise _GrammarError("'(' where an operator was expected")
            stack.append(("paren", "("))
        elif kind == ")":
            if expecting_operand:
                raise _GrammarError("')' where an operand was expected")
            while stack and stack[-1][0] != "paren":
                output.append(stack.pop())
            if not stack:
                raise _GrammarError("unmatched ')'")
            stack.pop()
            expecting_operand = False
        elif kind in ("+", "-") and expecting_operand:
            following = tokens[index + 1] if index + 1 < len(tokens) else None
            if kind == "+":
                pass  # unary plus does not change the value
            elif following is not None and following[0] == "digits":
                output.append(("negated_literal", following[1]))
                expecting_operand = False
                index += 2
                continue
            else:
                stack.append(("unary_minus", kind))
        elif kind in BINARY_PRECEDENCE:
            if expecting_operand:
                raise _GrammarError(f"operator {kind!r} where an operand was expected")
            precedence = BINARY_PRECEDENCE[kind]
            while stack and stack[-1][0] != "paren" and _stack_precedence(stack[-1]) >= precedence:
                output.append(stack.pop())
            stack.append(("binary", kind))
            expecting_operand = True
        else:
            raise _GrammarError(f"unexpected token {kind!r}")
        index += 1
    if expecting_operand:
        raise _GrammarError("expression ends where an operand was expected")
    while stack:
        item = stack.pop()
        if item[0] == "paren":
            raise _GrammarError("unmatched '('")
        output.append(item)
    return output


def _stack_precedence(item: tuple[str, str]) -> int:
    tag, symbol = item
    if tag == "unary_minus":
        return UNARY_MINUS_PRECEDENCE
    return BINARY_PRECEDENCE[symbol]


def _check_range(value: int) -> int:
    if not SIGNED_24_MINIMUM <= value <= SIGNED_24_MAXIMUM:
        raise _RangeViolation(value)
    return value


def _literal_value(digits: str) -> int:
    if len(digits) > MAXIMUM_LITERAL_DIGITS:
        raise _RangeViolation(digits)
    return int(digits, 10)


def _apply_binary(symbol: str, left: int, right: int) -> int:
    if symbol == "+":
        return _check_range(left + right)
    if symbol == "-":
        return _check_range(left - right)
    if symbol == "*":
        return _check_range(left * right)
    if right == 0:
        raise _RangeViolation("division by zero")
    quotient = math.trunc(Fraction(left, right))  # C semantics: truncate toward zero
    if symbol == "/":
        return _check_range(quotient)
    return _check_range(left - quotient * right)


def _evaluate_postfix(postfix: list[tuple[str, str]]) -> int:
    values: list[int] = []
    for tag, text in postfix:
        if tag == "literal":
            values.append(_check_range(_literal_value(text)))
        elif tag == "negated_literal":
            values.append(_check_range(-_literal_value(text)))
        elif tag == "unary_minus":
            values.append(_check_range(-values.pop()))
        else:
            right = values.pop()
            left = values.pop()
            values.append(_apply_binary(text, left, right))
    if len(values) != 1:
        raise AssertionError(f"postfix evaluation left {len(values)} values")
    return values[0]


def grammar_is_valid(expression: str) -> bool:
    """Syntax-only oracle: True when the grammar accepts the expression, ignoring range limits."""
    try:
        _to_postfix(_tokenize(expression))
    except _GrammarError:
        return False
    return True


def oracle_outcome(expression: str) -> tuple[str, int | None]:
    """Independent expected outcome: ("value", v), ("range", None), or ("syntax_or_range", None)."""
    try:
        postfix = _to_postfix(_tokenize(expression))
    except _GrammarError:
        return (CATEGORY_SYNTAX_OR_RANGE, None)
    try:
        return (CATEGORY_VALUE, _evaluate_postfix(postfix))
    except _RangeViolation:
        return (CATEGORY_RANGE, None)


# ---------------------------------------------------------------------------
# Candidate comparison
# ---------------------------------------------------------------------------


def candidate_outcome(evaluate: Callable[[str], object], expression: str) -> tuple[str, object]:
    """Run the candidate after R88's explicit trailing-ASCII-whitespace normalization.

    The independent grammar treats trailing ASCII whitespace as insignificant, while the legacy
    reference tokenizer rejects it. The fuzzer therefore strips only that suffix before invocation;
    this compatibility normalization is reported/tested rather than misclassified as evaluator parity.
    Any non-calc exception is recorded as a crash, not hidden.
    """
    expression = expression.rstrip(ASCII_WHITESPACE)
    try:
        return ("value", evaluate(expression))
    except Exception as error:  # noqa: BLE001 - every exception is classified and reported as a mismatch
        class_name = type(error).__name__
        if class_name == "CalcSyntaxError":
            return ("syntax", None)
        if class_name == "CalcRangeError":
            return ("range", None)
        return ("crash", class_name)


def candidate_crash_traceback_text(evaluate: Callable[[str], object], expression: str) -> str | None:
    """Hook for R107: the formatted Python traceback when the candidate raises a non-calc exception, else None.

    Calc syntax and range errors are expected outcomes, so they return None. The text feeds
    research.crash_signatures.RunRecord(traceback_text=...) for crash aggregation.
    """
    try:
        evaluate(expression)
    except Exception as error:  # noqa: BLE001 - classified by class name, same rule as candidate_outcome
        if type(error).__name__ in ("CalcSyntaxError", "CalcRangeError"):
            return None
        return "".join(traceback.format_exception(error))
    return None


def mismatch_kind(oracle: tuple[str, int | None], candidate: tuple[str, object]) -> str | None:
    """Return None when the candidate agrees with the oracle, otherwise a stable mismatch label."""
    oracle_category, oracle_value = oracle
    candidate_kind, candidate_value = candidate
    if candidate_kind == "crash":
        return "candidate_crashed"
    if oracle_category == CATEGORY_VALUE:
        if candidate_kind != "value":
            return "rejected_valid_expression"
        return None if candidate_value == oracle_value else "value_mismatch"
    if oracle_category == CATEGORY_RANGE:
        if candidate_kind == "range":
            return None
        if candidate_kind == "value":
            return "accepted_out_of_range"
        return "syntax_error_for_grammatical_expression"
    if candidate_kind in ("syntax", "range"):
        return None
    return "accepted_invalid_expression"


def compare_candidate_with_oracle(evaluate: Callable[[str], object], expression: str) -> str | None:
    """Return the mismatch label for one expression, or None when the candidate agrees with the oracle."""
    return mismatch_kind(oracle_outcome(expression), candidate_outcome(evaluate, expression))


def shrink_counterexample(
    evaluate: Callable[[str], object],
    expression: str,
    expected_mismatch_kind: str,
    maximum_evaluations: int = SHRINK_EVALUATION_LIMIT,
) -> str:
    """Greedily delete single characters while the same mismatch label still reproduces."""
    current = expression
    evaluations = 0
    changed = True
    while changed and evaluations < maximum_evaluations:
        changed = False
        for index in range(len(current)):
            smaller = current[:index] + current[index + 1 :]
            if not smaller:
                continue
            evaluations += 1
            if compare_candidate_with_oracle(evaluate, smaller) == expected_mismatch_kind:
                current = smaller
                changed = True
                break
            if evaluations >= maximum_evaluations:
                break
    return current


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Literal:
    digits: str


@dataclass(frozen=True)
class _Negation:
    child: object


@dataclass(frozen=True)
class _Binary:
    symbol: str
    left: object
    right: object


def _random_literal(rng: random.Random) -> _Literal:
    if rng.random() < 0.3:
        return _Literal(rng.choice(LITERAL_BOUNDARY_VALUES))
    return _Literal(str(rng.randrange(10 ** rng.randint(1, 6))))


def _random_tree(rng: random.Random, remaining_depth: int) -> object:
    if remaining_depth == 0 or rng.random() < 0.35:
        return _random_literal(rng)
    if rng.random() < 0.2:
        return _Negation(_random_tree(rng, remaining_depth - 1))
    symbol = rng.choice("+-*/%")
    return _Binary(symbol, _random_tree(rng, remaining_depth - 1), _random_tree(rng, remaining_depth - 1))


def _tree_depth(node: object) -> int:
    """Return generated operator/negation depth; a literal has depth zero."""
    if isinstance(node, _Literal):
        return 0
    if isinstance(node, _Negation):
        return 1 + _tree_depth(node.child)
    if isinstance(node, _Binary):
        return 1 + max(_tree_depth(node.left), _tree_depth(node.right))
    raise TypeError(f"unknown generated expression node: {type(node).__name__}")


def _render(node: object) -> str:
    if isinstance(node, _Literal):
        return node.digits
    if isinstance(node, _Negation):
        if isinstance(node.child, _Literal):
            return "-" + node.child.digits
        return "-(" + _render(node.child) + ")"
    assert isinstance(node, _Binary)
    return "(" + _render(node.left) + " " + node.symbol + " " + _render(node.right) + ")"


def _mutate(rng: random.Random, text: str) -> str:
    for _ in range(rng.randint(1, 3)):
        operation = rng.choice(("insert", "delete", "replace"))
        if operation == "insert":
            position = rng.randint(0, len(text))
            text = text[:position] + rng.choice(MUTATION_ALPHABET) + text[position:]
        elif text:
            position = rng.randrange(len(text))
            if operation == "delete":
                text = text[:position] + text[position + 1 :]
            else:
                text = text[:position] + rng.choice(MUTATION_ALPHABET) + text[position + 1 :]
    return text


def _next_expression(rng: random.Random, maximum_expression_depth: int) -> tuple[str, int]:
    if rng.random() < RANDOM_STRING_PROBABILITY:
        return "".join(rng.choice(MUTATION_ALPHABET) for _ in range(rng.randint(1, 12))), 0
    tree = _random_tree(rng, maximum_expression_depth)
    depth = _tree_depth(tree)
    text = _render(tree)
    if rng.random() < MUTATION_PROBABILITY:
        text = _mutate(rng, text)
    return text, depth


# ---------------------------------------------------------------------------
# Campaign
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Counterexample:
    expression: str
    shrunk_expression: str
    mismatch_kind: str
    oracle_category: str
    oracle_value: int | None
    candidate_kind: str
    candidate_value: object


@dataclass(frozen=True)
class FuzzReport:
    seed: int
    cases_run: int
    stopped_reason: str
    elapsed_seconds: float
    longest_expression_characters: int
    maximum_generated_depth: int
    counterexamples: tuple[Counterexample, ...]


def _persist_counterexample(directory: Path, counterexample: Counterexample, seed: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(counterexample.shrunk_expression.encode("utf-8")).hexdigest()[:16]
    record = {
        "seed": seed,
        "expression": counterexample.expression,
        "shrunk_expression": counterexample.shrunk_expression,
        "mismatch_kind": counterexample.mismatch_kind,
        "oracle_category": counterexample.oracle_category,
        "oracle_value": counterexample.oracle_value,
        "candidate_kind": counterexample.candidate_kind,
        "candidate_value": counterexample.candidate_value,
    }
    (directory / f"counterexample_{digest}.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def run_fuzz_campaign(
    evaluate: Callable[[str], object],
    *,
    seed: int,
    max_cases: int,
    max_expression_depth: int,
    max_seconds: float,
    max_expression_characters: int = DEFAULT_MAXIMUM_EXPRESSION_CHARACTERS,
    counterexample_directory: Path | None = None,
    max_counterexamples: int = 20,
) -> FuzzReport:
    """Fuzz the candidate against the oracle until a case, time or counterexample limit is reached."""
    if max_cases < 0:
        raise ValueError(f"max_cases must be non-negative, got {max_cases}")
    if max_expression_depth < 0:
        raise ValueError(f"max_expression_depth must be non-negative, got {max_expression_depth}")
    if max_seconds < 0:
        raise ValueError(f"max_seconds must be non-negative, got {max_seconds}")
    if max_expression_characters < 1:
        raise ValueError(f"max_expression_characters must be at least 1, got {max_expression_characters}")

    rng = random.Random(seed)
    start = time.monotonic()
    attempt_limit = max_cases * 20 + 100
    attempts = 0
    cases_run = 0
    longest = 0
    maximum_generated_depth = 0
    found: dict[str, Counterexample] = {}
    stopped_reason = "case_limit"
    while True:
        if cases_run >= max_cases:
            stopped_reason = "case_limit"
            break
        if time.monotonic() - start >= max_seconds:
            stopped_reason = "time_limit"
            break
        if len(found) >= max_counterexamples:
            stopped_reason = "counterexample_limit"
            break
        attempts += 1
        if attempts > attempt_limit:
            stopped_reason = "attempt_limit"
            break
        expression, generated_depth = _next_expression(rng, max_expression_depth)
        if len(expression) > max_expression_characters:
            continue
        if generated_depth > max_expression_depth:
            raise AssertionError(
                f"generated expression depth {generated_depth} exceeds bound {max_expression_depth}"
            )
        maximum_generated_depth = max(maximum_generated_depth, generated_depth)
        cases_run += 1
        longest = max(longest, len(expression))
        kind = compare_candidate_with_oracle(evaluate, expression)
        if kind is None:
            continue
        shrunk = shrink_counterexample(evaluate, expression, kind)
        if shrunk in found:
            continue
        shrunk_oracle = oracle_outcome(shrunk)
        shrunk_candidate = candidate_outcome(evaluate, shrunk)
        counterexample = Counterexample(
            expression=expression,
            shrunk_expression=shrunk,
            mismatch_kind=kind,
            oracle_category=shrunk_oracle[0],
            oracle_value=shrunk_oracle[1],
            candidate_kind=shrunk_candidate[0],
            candidate_value=shrunk_candidate[1],
        )
        found[shrunk] = counterexample
        if counterexample_directory is not None:
            _persist_counterexample(counterexample_directory, counterexample, seed)

    return FuzzReport(
        seed=seed,
        cases_run=cases_run,
        stopped_reason=stopped_reason,
        elapsed_seconds=time.monotonic() - start,
        longest_expression_characters=longest,
        maximum_generated_depth=maximum_generated_depth,
        counterexamples=tuple(found.values()),
    )

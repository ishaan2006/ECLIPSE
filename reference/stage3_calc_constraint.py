"""Token-level constraint for the expression the Stage 3 model writes between ``<calc>`` and ``</calc>``.

The model's arithmetic errors are mostly operand copy errors (``351+90`` for ``351+905``, ``66*777`` for
``6*7``). The runtime already owns the arithmetic; this module also makes it own operand spelling: inside a
``<calc>`` span the model may only choose among expression tokens that keep the expression well formed and keep
every number equal to a number that is in the context or in a short list of unit constants.

Everything works on ``tok_v1`` token IDs and small integers, so the C runtime can port it line for line. In
``tok_v1`` every digit and every operator is its own single-character token, which is what makes that possible
(``tests/test_stage3_calc_constraint.py`` checks the IDs against the tokenizer).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

CALC_CLOSE_TOKEN_ID = 7
DIGIT_CHARACTER_BY_TOKEN_ID = {
    982: "0", 985: "1", 983: "2", 986: "3", 988: "4", 996: "5", 992: "6", 989: "7", 984: "8", 1001: "9",
}
MINUS_TOKEN_ID = 981
STAR_TOKEN_ID = 995
PLUS_TOKEN_ID = 997
SLASH_TOKEN_ID = 998
PERCENT_TOKEN_ID = 1000
OPEN_BRACKET_TOKEN_ID = 1003
CLOSE_BRACKET_TOKEN_ID = 1004
BINARY_ONLY_OPERATOR_TOKEN_IDS = (STAR_TOKEN_ID, PLUS_TOKEN_ID, SLASH_TOKEN_ID, PERCENT_TOKEN_ID)

# Ascending token-ID order: the runtime breaks logit ties toward the lowest ID.
EXPRESSION_TOKEN_IDS = tuple(sorted(
    (CALC_CLOSE_TOKEN_ID, MINUS_TOKEN_ID, OPEN_BRACKET_TOKEN_ID, CLOSE_BRACKET_TOKEN_ID,
     *BINARY_ONLY_OPERATOR_TOKEN_IDS, *DIGIT_CHARACTER_BY_TOKEN_ID)
))

# Numbers that appear in a training <calc> span without appearing in its context, at least 5 times, counted on
# the 2,524 training rows that exclude the selection split (unit factors, plus 2). See E048 hypothesis.md.
UNIT_CONSTANT_NUMBERS = (
    "1000", "60", "100", "12", "3", "7", "24", "36", "16", "365", "3600", "5280", "10", "168", "2",
)

MAXIMUM_LITERAL_DIGITS = 7   # same limit as reference/stage3_calc_evaluator.py
MAXIMUM_BRACKET_DEPTH = 4

CONSTRAINT_MODES = ("numbers", "grammar", "grammar_once")

# What the previous expression token was.
_AT_START = 0          # directly after <calc>
_AFTER_OPERATOR = 1    # after a binary operator
_AFTER_UNARY_MINUS = 2
_AFTER_OPEN_BRACKET = 3
_IN_NUMBER = 4
_AFTER_CLOSE_BRACKET = 5
_OPERAND_EXPECTED = (_AT_START, _AFTER_OPERATOR, _AFTER_UNARY_MINUS, _AFTER_OPEN_BRACKET)


def collect_context_numbers(context_token_ids: Sequence[int]) -> list[str]:
    """Return every maximal run of digit tokens in the context, in order, repeats kept.

    Runs longer than the evaluator's 7-digit literal limit are dropped: the model could not use them anyway.
    """
    numbers: list[str] = []
    current = ""
    for token_id in context_token_ids:
        digit = DIGIT_CHARACTER_BY_TOKEN_ID.get(int(token_id))
        if digit is not None:
            current += digit
            continue
        if current and len(current) <= MAXIMUM_LITERAL_DIGITS:
            numbers.append(current)
        current = ""
    if current and len(current) <= MAXIMUM_LITERAL_DIGITS:
        numbers.append(current)
    return numbers


class CalcExpressionConstraint:
    """State machine over the expression tokens of one ``<calc>`` span.

    ``numbers``: only the operand rule. A digit must keep the number a prefix of an allowed number, and a number
    may end only when it is an allowed number. Any expression token may follow any other.

    ``grammar``: the operand rule plus operand/operator alternation and balanced brackets, so a span that reaches
    ``</calc>`` is always accepted by the evaluator's grammar.

    ``grammar_once``: ``grammar`` plus a use count. A context number may be used as often as it occurs in the
    context, plus once more if it is also a unit constant; a pure constant once.
    """

    def __init__(self, context_numbers: Sequence[str], mode: str) -> None:
        if mode not in CONSTRAINT_MODES:
            raise ValueError(f"unknown constraint mode {mode!r}; expected one of {CONSTRAINT_MODES}")
        for number in context_numbers:
            if not number or not number.isascii() or not number.isdigit() or len(number) > MAXIMUM_LITERAL_DIGITS:
                raise ValueError(f"context number {number!r} is not a digit string of 1 to 7 digits")
        self.mode = mode
        self.uses_left: Counter[str] = Counter(context_numbers)
        self.uses_left.update(UNIT_CONSTANT_NUMBERS)
        self.current_number = ""
        self.bracket_depth = 0
        self.previous = _AT_START

    # ---- operand rule -------------------------------------------------------------------------------------

    def _number_is_available(self, number: str) -> bool:
        return self.uses_left[number] > 0 if self.mode == "grammar_once" else number in self.uses_left

    def _is_prefix_of_available_number(self, digits: str) -> bool:
        return any(number.startswith(digits) and self._number_is_available(number) for number in self.uses_left)

    def _current_number_may_end(self) -> bool:
        return self.current_number == "" or self._number_is_available(self.current_number)

    def _another_operand_stays_possible(self) -> bool:
        """In grammar_once, an operator needs a number that is still unused after the current one is spent."""
        if self.mode != "grammar_once":
            return True
        spent = self.current_number
        return any(count - (1 if number == spent else 0) > 0 for number, count in self.uses_left.items())

    # ---- public API ---------------------------------------------------------------------------------------

    def token_is_allowed(self, token_id: int) -> bool:
        token_id = int(token_id)
        digit = DIGIT_CHARACTER_BY_TOKEN_ID.get(token_id)
        grammar = self.mode != "numbers"
        operand_complete = (
            (self.previous == _IN_NUMBER and self._current_number_may_end())
            or self.previous == _AFTER_CLOSE_BRACKET
        )

        if digit is not None:
            if grammar and self.previous == _AFTER_CLOSE_BRACKET:
                return False
            candidate = self.current_number + digit
            return len(candidate) <= MAXIMUM_LITERAL_DIGITS and self._is_prefix_of_available_number(candidate)

        if token_id not in EXPRESSION_TOKEN_IDS:
            return False
        if not self._current_number_may_end():
            return False  # the number being written is not an allowed number yet
        if not grammar:
            return True

        if token_id == CALC_CLOSE_TOKEN_ID:
            return operand_complete and self.bracket_depth == 0
        if token_id == CLOSE_BRACKET_TOKEN_ID:
            return operand_complete and self.bracket_depth > 0
        if token_id == OPEN_BRACKET_TOKEN_ID:
            return (self.previous in _OPERAND_EXPECTED and self.bracket_depth < MAXIMUM_BRACKET_DEPTH
                    and self._another_operand_stays_possible())
        if token_id == MINUS_TOKEN_ID and self.previous in (_AT_START, _AFTER_OPERATOR, _AFTER_OPEN_BRACKET):
            return self._another_operand_stays_possible()  # unary minus
        # binary operator (including binary minus)
        return operand_complete and self._another_operand_stays_possible()

    def allowed_token_ids(self) -> list[int]:
        """Allowed expression tokens in ascending ID order (at most 18 candidates)."""
        return [token_id for token_id in EXPRESSION_TOKEN_IDS if self.token_is_allowed(token_id)]

    def advance(self, token_id: int) -> None:
        """Consume one expression token. The token must be allowed."""
        token_id = int(token_id)
        if not self.token_is_allowed(token_id):
            raise ValueError(f"token {token_id} is not allowed in the current <calc> state")
        digit = DIGIT_CHARACTER_BY_TOKEN_ID.get(token_id)
        if digit is not None:
            self.current_number += digit
            self.previous = _IN_NUMBER
            return
        if self.current_number:
            self.uses_left[self.current_number] -= 1
            self.current_number = ""
        if token_id == OPEN_BRACKET_TOKEN_ID:
            self.bracket_depth += 1
            self.previous = _AFTER_OPEN_BRACKET
        elif token_id == CLOSE_BRACKET_TOKEN_ID:
            self.bracket_depth -= 1
            self.previous = _AFTER_CLOSE_BRACKET
        elif token_id == MINUS_TOKEN_ID and self.previous in (_AT_START, _AFTER_OPERATOR, _AFTER_OPEN_BRACKET):
            self.previous = _AFTER_UNARY_MINUS
        elif token_id != CALC_CLOSE_TOKEN_ID:
            self.previous = _AFTER_OPERATOR


def expression_tokens_are_accepted(
    expression_token_ids: Sequence[int], context_numbers: Sequence[str], mode: str
) -> bool:
    """True when the constraint would let the model write exactly this expression and then close the span."""
    constraint = CalcExpressionConstraint(context_numbers, mode)
    for token_id in (*expression_token_ids, CALC_CLOSE_TOKEN_ID):
        if not constraint.token_is_allowed(token_id):
            return False
        constraint.advance(token_id)
    return True

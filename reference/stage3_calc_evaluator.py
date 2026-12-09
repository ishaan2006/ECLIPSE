"""Integer oracle for the Stage 3 ``<calc>`` expression grammar."""

from __future__ import annotations

import re

SIGNED_24_MINIMUM = -(1 << 23)
SIGNED_24_MAXIMUM = (1 << 23) - 1
MAXIMUM_LITERAL_DIGITS = 7
_TOKEN_PATTERN = re.compile(r"\s*(?:(\d+)|(.))")


class CalcSyntaxError(ValueError):
    """The expression does not use the accepted calculator grammar."""


class CalcRangeError(ValueError):
    """A literal or intermediate result exceeds the signed 24-bit range."""


class _Parser:
    def __init__(self, expression: str) -> None:
        if not isinstance(expression, str) or not expression:
            raise CalcSyntaxError("expression must be a non-empty string")
        self.tokens: list[str] = []
        offset = 0
        while offset < len(expression):
            match = _TOKEN_PATTERN.match(expression, offset)
            if match is None:
                if expression[offset:].isspace():
                    break
                raise CalcSyntaxError(f"invalid character at offset {offset}")
            digits, symbol = match.groups()
            token = digits if digits is not None else symbol
            if digits is not None and len(digits) > MAXIMUM_LITERAL_DIGITS:
                raise CalcRangeError("integer literal has more than 7 digits")
            if digits is None and symbol not in "+-*/%()":
                raise CalcSyntaxError(f"unsupported character {symbol!r}")
            self.tokens.append(token)
            offset = match.end()
        self.index = 0

    def _peek(self) -> str | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise CalcSyntaxError("unexpected end of expression")
        self.index += 1
        return token

    @staticmethod
    def _check_range(value: int) -> int:
        if not SIGNED_24_MINIMUM <= value <= SIGNED_24_MAXIMUM:
            raise CalcRangeError("intermediate value exceeds signed 24-bit range")
        return value

    def parse(self) -> int:
        value = self._sum()
        if self._peek() is not None:
            raise CalcSyntaxError(f"unexpected token {self._peek()!r}")
        return self._check_range(value)

    def _sum(self) -> int:
        value = self._product()
        while self._peek() in ("+", "-"):
            operator = self._take()
            right = self._product()
            value = self._check_range(value + right if operator == "+" else value - right)
        return value

    def _product(self) -> int:
        value = self._unary()
        while self._peek() in ("*", "/", "%"):
            operator = self._take()
            right = self._unary()
            if operator == "*":
                value = self._check_range(value * right)
            elif right == 0:
                raise CalcRangeError("division by zero")
            else:
                quotient = abs(value) // abs(right)
                if (value < 0) != (right < 0):
                    quotient = -quotient
                value = self._check_range(quotient if operator == "/" else value - quotient * right)
        return value

    def _unary(self) -> int:
        if self._peek() == "+":
            self._take()
            return self._unary()
        if self._peek() == "-":
            self._take()
            # The signed minimum is one larger in magnitude than the positive
            # maximum, but the literal itself still has only seven digits.
            next_token = self._peek()
            if next_token is not None and next_token.isdigit():
                self._take()
                return self._check_range(-int(next_token, 10))
            return self._check_range(-self._unary())
        if self._peek() == "(":
            self._take()
            value = self._sum()
            if self._take() != ")":
                raise CalcSyntaxError("expected closing parenthesis")
            return value
        token = self._take()
        if not token.isdigit():
            raise CalcSyntaxError(f"expected integer, got {token!r}")
        return self._check_range(int(token, 10))


def evaluate_expression(expression: str) -> int:
    """Evaluate an expression with C-style division and signed 24-bit intermediates."""
    return _Parser(expression).parse()


def evaluate_expression_or_error(expression: str) -> str:
    """Return decimal result, or the runtime's literal ``ERR`` for invalid math."""
    try:
        return str(evaluate_expression(expression))
    except (CalcSyntaxError, CalcRangeError):
        return "ERR"

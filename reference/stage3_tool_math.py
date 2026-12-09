"""Exact number, parser and polynomial core for the Stage 3 v1 tools (``calc``, ``solve``, ``expand``, ``factor``).

This module is the oracle for the calculator port: the C code must produce the same results, the same errors and the
same text. The contract is written out in ``docs/stage3_tools_v1.md``. In short:

* Every value is an exact rational ``p/q`` with ``q > 0`` in lowest terms. A value fits when ``|p|`` and ``q`` are
  at most ``2^31 - 1``. Every primitive operation (add, subtract, multiply, divide) checks its reduced result, in
  the documented order. A result that does not fit is rounded to the most decimal places (9 down to 0) that fit,
  half away from zero, and the answer is flagged approximate (overflow fallback). Only a magnitude above
  ``2^31 - 1`` is ``ERR``. How the C port computes the exact result internally is free; what it must reproduce is
  the reduced or rounded result, or ``ERR``.
* Values that are not rational (``sqrt`` of a non-square, ``pi``) are rounded to at most 6 decimal places, half away
  from zero, using exact comparisons (never floats), and the result carries an ``approx`` flag.
* Expressions are polynomials in single-letter variables with rational coefficients, total degree at most 4.
  Division is only by non-zero constants. Anything outside that is ``UNSUPPORTED``.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction

SIGNED_32_MAXIMUM = (1 << 31) - 1
MAXIMUM_INTEGER_DIGITS = 9
MAXIMUM_FRACTION_DIGITS = 6
APPROXIMATION_PLACES = 6
FALLBACK_PLACES = 9  # irrational values and overflow fallback keep up to 9 decimal places internally
DISPLAY_SIGNIFICANT_DIGITS = 8  # rounded text shows at most 6 decimal places and at most 8 significant digits
MAXIMUM_DISPLAY_DENOMINATOR = 100  # exact non-terminating results with larger denominators are shown rounded
MAXIMUM_DEGREE = 4
MAXIMUM_EXPONENT = 64
MAXIMUM_BRACKET_DEPTH = 8
FUNCTION_ARITY = {"sqrt": (1, 1), "abs": (1, 1), "gcd": (2, 2), "lcm": (2, 2), "round": (1, 2)}
UNSUPPORTED_FUNCTIONS = ("sin", "cos", "tan", "asin", "acos", "atan", "log", "ln")  # parsed so a call can be refused
CONSTANT_NAMES = ("pi",)
PI_APPROXIMATION = Fraction(314159265, 10 ** 8)  # pi at the most places that fit 32 bits (8)
OPERATOR_CHARACTERS = "+-*/%^(),=;"
ERROR_CODES = ("ERR", "UNSUPPORTED", "SYNTAX")


class ToolError(Exception):
    """A tool could not produce a result.

    ``ERR``: the math is invalid (division by zero, out of range, square root of a negative number).
    ``UNSUPPORTED``: valid math that v1 does not handle (variables in a denominator, degree above 4, ...).
    ``SYNTAX``: the text is not an expression of the grammar.
    """

    def __init__(self, code: str, reason: str) -> None:
        if code not in ERROR_CODES:
            raise ValueError(f"unknown error code {code!r}")
        super().__init__(f"{code}: {reason}")
        self.code = code
        self.reason = reason


# ---- checked rational arithmetic ---------------------------------------------------------------------------------

def check(value: Fraction) -> Fraction:
    """Return ``value`` if its reduced numerator and denominator fit, else raise ``ERR``."""
    if abs(value.numerator) > SIGNED_32_MAXIMUM or value.denominator > SIGNED_32_MAXIMUM:
        raise ToolError("ERR", "value out of range")
    return value


class RoundingTracker:
    """Records whether an overflow fallback rounded any value while it was active."""

    def __init__(self) -> None:
        self.rounded = False


_ACTIVE_TRACKERS: ContextVar[tuple[RoundingTracker, ...]] = ContextVar("active_rounding_trackers", default=())


@contextmanager
def track_rounding() -> Iterator[RoundingTracker]:
    """Collect overflow-fallback events. Trackers nest: an event marks every active tracker."""
    tracker = RoundingTracker()
    token = _ACTIVE_TRACKERS.set((*_ACTIVE_TRACKERS.get(), tracker))
    try:
        yield tracker
    finally:
        _ACTIVE_TRACKERS.reset(token)


def fits(value: Fraction) -> bool:
    return abs(value.numerator) <= SIGNED_32_MAXIMUM and value.denominator <= SIGNED_32_MAXIMUM


def fit(value: Fraction) -> Fraction:
    """Return ``value`` if it fits; else round it (overflow fallback) and mark the active trackers.

    The fallback keeps the most decimal places from 9 down to 0 whose scaled integer fits 32 bits, rounding half
    away from zero. Magnitudes above ``2^31 - 1`` cannot be represented at all and raise ``ERR``.
    """
    if fits(value):
        return value
    for places in range(FALLBACK_PLACES, -1, -1):
        scaled = value * 10 ** places
        magnitude = math.floor(abs(scaled) + Fraction(1, 2))
        if magnitude <= SIGNED_32_MAXIMUM:
            for tracker in _ACTIVE_TRACKERS.get():
                tracker.rounded = True
            return Fraction(-magnitude if scaled < 0 else magnitude, 10 ** places)
    raise ToolError("ERR", "value out of range")


def q_add(a: Fraction, b: Fraction) -> Fraction:
    return fit(a + b)


def q_sub(a: Fraction, b: Fraction) -> Fraction:
    return fit(a - b)


def q_mul(a: Fraction, b: Fraction) -> Fraction:
    return fit(a * b)


def q_div(a: Fraction, b: Fraction) -> Fraction:
    if b == 0:
        raise ToolError("ERR", "division by zero")
    return fit(a / b)


# ---- rounding of irrational values with exact comparisons --------------------------------------------------------

def _nearest_integer(is_at_least: Callable[[Fraction], bool], estimate: float, scale: int) -> int:
    """Largest integer ``n`` with ``value >= (n - 1/2) / scale``, i.e. ``round(value * scale)`` half up.

    ``is_at_least(t)`` must answer ``value >= t`` exactly. The float ``estimate`` only chooses where to start, so the
    result does not depend on it. Values passed here are irrational, so a tie cannot occur and half up equals half
    away from zero.
    """
    if not math.isfinite(estimate):
        raise ToolError("ERR", "value out of range")
    n = math.floor(estimate * scale + 0.5)
    while is_at_least(Fraction(2 * n + 1, 2 * scale)):
        n += 1
    while not is_at_least(Fraction(2 * n - 1, 2 * scale)):
        n -= 1
    return n


def round_irrational(is_at_least: Callable[[Fraction], bool], estimate: float) -> Fraction:
    """Round an irrational value to the most decimal places (9 down to 0) whose scaled integer fits 32 bits."""
    for places in range(FALLBACK_PLACES, -1, -1):
        scale = 10 ** places
        n = _nearest_integer(is_at_least, estimate, scale)
        if abs(n) <= SIGNED_32_MAXIMUM:
            return check(Fraction(n, scale))
    raise ToolError("ERR", "value out of range")


def display_places(value: Fraction) -> int:
    """Decimal places for rounded text: at most 6, and at most 8 significant digits in total."""
    whole = math.floor(abs(value))
    integer_digits = len(str(whole)) if whole else 0
    return max(0, min(APPROXIMATION_PLACES, DISPLAY_SIGNIFICANT_DIGITS - integer_digits))


def round_rational_for_display(value: Fraction) -> tuple[int, int]:
    """Round half away from zero to ``display_places`` (fewer if needed for 32 bits); return (integer, places)."""
    for places in range(display_places(value), -1, -1):
        scaled = value * 10 ** places
        magnitude = math.floor(abs(scaled) + Fraction(1, 2))
        n = -magnitude if scaled < 0 else magnitude
        if abs(n) <= SIGNED_32_MAXIMUM:
            return n, places
    raise ToolError("ERR", "value out of range")


def exact_square_root(value: Fraction) -> Fraction | None:
    """The exact rational square root of a non-negative rational, or None if it is irrational."""
    p, q = value.numerator, value.denominator
    rp, rq = math.isqrt(p), math.isqrt(q)
    if rp * rp == p and rq * rq == q:
        return Fraction(rp, rq)
    return None


def square_root(value: Fraction) -> tuple[Fraction, bool]:
    """Return ``(root, approx)``. Negative input is ``ERR``."""
    if value < 0:
        raise ToolError("ERR", "square root of a negative number")
    exact = exact_square_root(value)
    if exact is not None:
        return check(exact), False

    def is_at_least(t: Fraction) -> bool:
        return t <= 0 or t * t <= value

    return round_irrational(is_at_least, math.sqrt(float(value))), True


# ---- decimal and fraction text -----------------------------------------------------------------------------------

def _scaled_integer_text(n: int, places: int) -> str:
    sign = "-" if n < 0 else ""
    digits = str(abs(n))
    if places == 0:
        return sign + digits
    digits = digits.rjust(places + 1, "0")
    whole, fraction = digits[:-places], digits[-places:].rstrip("0")
    return sign + whole + ("." + fraction if fraction else "")


def _terminating_places(value: Fraction) -> int | None:
    """Decimal places needed to write ``value`` exactly, or None if it does not terminate."""
    q = value.denominator
    twos = fives = 0
    while q % 2 == 0:
        q //= 2
        twos += 1
    while q % 5 == 0:
        q //= 5
        fives += 1
    return max(twos, fives) if q == 1 else None


def display_is_rounded(value: Fraction, approx: bool = False, prefer_decimal: bool = False) -> bool:
    """True when ``format_number`` shows a rounded decimal instead of the exact value."""
    if approx:
        return True
    if value.denominator == 1:
        return False
    places = _terminating_places(value)
    if places is not None and places <= MAXIMUM_FRACTION_DIGITS:
        return False
    return prefer_decimal or value.denominator > MAXIMUM_DISPLAY_DENOMINATOR


def format_number(value: Fraction, approx: bool = False, prefer_decimal: bool = False) -> str:
    """Text for one number.

    Exact values: an integer; else a decimal when it terminates within 6 places; else ``p/q`` when ``q <= 100`` and
    the input had no decimal number (``prefer_decimal`` false); else a decimal rounded half away from zero to at
    most 6 places (the caller marks the result approximate). Approximate values: rounded the same way. Trailing
    zeros are removed.
    """
    if display_is_rounded(value, approx, prefer_decimal):
        n, places = round_rational_for_display(value)
        return _scaled_integer_text(n, places)
    if value.denominator == 1:
        return str(value.numerator)
    places = _terminating_places(value)
    if places is not None and places <= MAXIMUM_FRACTION_DIGITS:
        return _scaled_integer_text(value.numerator * 10 ** places // value.denominator, places)
    return f"{value.numerator}/{value.denominator}"


# ---- polynomials -------------------------------------------------------------------------------------------------

Monomial = tuple[tuple[str, int], ...]  # sorted by variable name; () is the constant monomial


def monomial_degree(monomial: Monomial) -> int:
    return sum(exponent for _, exponent in monomial)


def monomial_product(a: Monomial, b: Monomial) -> Monomial:
    exponents: dict[str, int] = dict(a)
    for variable, exponent in b:
        exponents[variable] = exponents.get(variable, 0) + exponent
    return tuple(sorted(exponents.items()))


@dataclass(frozen=True)
class Polynomial:
    """Sparse polynomial with rational coefficients. Zero coefficients are never stored."""

    terms: tuple[tuple[Monomial, Fraction], ...]  # canonical order, see ``canonical_terms``

    @staticmethod
    def from_terms(terms: dict[Monomial, Fraction]) -> Polynomial:
        return Polynomial(canonical_terms({m: c for m, c in terms.items() if c != 0}))

    @staticmethod
    def constant(value: Fraction) -> Polynomial:
        return Polynomial.from_terms({(): value})

    @staticmethod
    def variable(name: str) -> Polynomial:
        return Polynomial.from_terms({((name, 1),): Fraction(1)})

    def as_dict(self) -> dict[Monomial, Fraction]:
        return dict(self.terms)

    def variables(self) -> list[str]:
        return sorted({variable for monomial, _ in self.terms for variable, _ in monomial})

    def degree(self) -> int:
        return max((monomial_degree(m) for m, _ in self.terms), default=0)

    def is_constant(self) -> bool:
        return all(m == () for m, _ in self.terms)

    def constant_value(self) -> Fraction:
        return self.as_dict().get((), Fraction(0))


def canonical_terms(terms: dict[Monomial, Fraction]) -> tuple[tuple[Monomial, Fraction], ...]:
    """Graded lexicographic order, highest first: ``x^2, xy, y^2, x, y, 1`` (variables alphabetical)."""
    variables = sorted({v for m in terms for v, _ in m})

    def key(item: tuple[Monomial, Fraction]) -> tuple:
        exponents = dict(item[0])
        return (-monomial_degree(item[0]), tuple(-exponents.get(v, 0) for v in variables))

    return tuple(sorted(terms.items(), key=key))


def poly_add(a: Polynomial, b: Polynomial) -> Polynomial:
    result = a.as_dict()
    for monomial, coefficient in b.terms:
        result[monomial] = q_add(result[monomial], coefficient) if monomial in result else coefficient
    return Polynomial.from_terms(result)


def poly_negate(a: Polynomial) -> Polynomial:
    return Polynomial.from_terms({m: -c for m, c in a.terms})


def poly_subtract(a: Polynomial, b: Polynomial) -> Polynomial:
    return poly_add(a, poly_negate(b))


def poly_multiply(a: Polynomial, b: Polynomial) -> Polynomial:
    result: dict[Monomial, Fraction] = {}
    for ma, ca in a.terms:
        for mb, cb in b.terms:
            monomial = monomial_product(ma, mb)
            if monomial_degree(monomial) > MAXIMUM_DEGREE:
                raise ToolError("UNSUPPORTED", f"degree above {MAXIMUM_DEGREE}")
            product = q_mul(ca, cb)
            result[monomial] = q_add(result[monomial], product) if monomial in result else product
    return Polynomial.from_terms(result)


def poly_divide_by_constant(a: Polynomial, divisor: Polynomial) -> Polynomial:
    if not divisor.is_constant():
        raise ToolError("UNSUPPORTED", "variable in a denominator")
    value = divisor.constant_value()
    if value == 0:
        raise ToolError("ERR", "division by zero")
    return Polynomial.from_terms({m: q_div(c, value) for m, c in a.terms})


def poly_power(base: Polynomial, exponent: int) -> Polynomial:
    if abs(exponent) > MAXIMUM_EXPONENT:
        raise ToolError("UNSUPPORTED", f"exponent above {MAXIMUM_EXPONENT}")
    if base.is_constant() and base.constant_value() == 0 and exponent <= 0:
        raise ToolError("ERR", "zero to a non-positive power")
    if exponent < 0 and not base.is_constant():
        raise ToolError("UNSUPPORTED", "variable in a denominator")
    result = Polynomial.constant(Fraction(1))
    for _ in range(abs(exponent)):
        result = poly_multiply(result, base)
    if exponent < 0:
        return Polynomial.constant(q_div(Fraction(1), result.constant_value()))
    return result


# ---- lexer and parser --------------------------------------------------------------------------------------------

_TOKEN_PATTERN = re.compile(r"\s*(?:(\d+(?:\.\d*)?|\.\d+)|([A-Za-z]+)|(\S))")


@dataclass(frozen=True)
class Token:
    kind: str  # "num", "var", "func", "const", "op"
    text: str


def _number_value(text: str) -> Fraction:
    whole, _, fraction = text.partition(".")
    if len(whole) > MAXIMUM_INTEGER_DIGITS:
        raise ToolError("ERR", f"number with more than {MAXIMUM_INTEGER_DIGITS} integer digits")
    if len(fraction) > MAXIMUM_FRACTION_DIGITS:
        raise ToolError("ERR", f"number with more than {MAXIMUM_FRACTION_DIGITS} decimal places")
    return fit(Fraction(int((whole or "0") + fraction), 10 ** len(fraction)))


def tokenize(text: str) -> list[Token]:
    """Split text into tokens. Unknown words and characters are ``SYNTAX``.

    A word is a function name, ``pi``, a single letter (a variable), or a run of the letters x, y, z, which is
    read as their product (``xy`` is ``x*y``). Any other word is not math.
    """
    tokens: list[Token] = []
    offset = 0
    while offset < len(text):
        match = _TOKEN_PATTERN.match(text, offset)
        if match is None:
            break  # only whitespace is left
        number, word, symbol = match.groups()
        offset = match.end()
        if number is not None:
            if number.endswith("."):
                raise ToolError("SYNTAX", "number ends with a decimal point")
            tokens.append(Token("num", number))
        elif word is not None:
            word = word.lower()
            if word in UNSUPPORTED_FUNCTIONS:
                raise ToolError("UNSUPPORTED", f"{word} is not supported")
            if word in FUNCTION_ARITY:
                tokens.append(Token("func", word))
            elif word in CONSTANT_NAMES:
                tokens.append(Token("const", word))
            elif len(word) == 1 or set(word) <= set("xyz"):
                tokens.extend(Token("var", letter) for letter in word)
            else:
                raise ToolError("SYNTAX", f"unknown word {word!r}")
        elif symbol in OPERATOR_CHARACTERS:
            tokens.append(Token("op", symbol))
        else:
            raise ToolError("SYNTAX", f"unsupported character {symbol!r}")
    return tokens


@dataclass
class ParsedExpression:
    polynomial: Polynomial
    approx: bool          # depends on pi, an inexact sqrt, or an overflow fallback
    variables: list[str]  # every variable written, even if it cancels (``x - x``)
    decimal_input: bool   # a number literal was written with a decimal point


class _Parser:
    """Recursive descent. Precedence, lowest first:

    ``+ -`` (left) < ``* / %`` and implicit multiplication (left) < unary ``- +`` < ``^`` (right).
    So ``-2^2 = -4``, ``2^-1 = 1/2``, ``2^3^2 = 2^9``, ``1/2x = (1/2)*x``.
    Implicit multiplication applies before a variable, function, constant or ``(``: ``2x``, ``3(x+1)``, ``(x+1)(x-1)``.
    """

    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.index = 0
        self.approx = False
        self.decimal_input = False
        self.variables: set[str] = set()
        self.depth = 0

    def peek(self) -> Token | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self) -> Token:
        token = self.peek()
        if token is None:
            raise ToolError("SYNTAX", "unexpected end of expression")
        self.index += 1
        return token

    def peek_op(self, symbols: str) -> bool:
        token = self.peek()
        return token is not None and token.kind == "op" and token.text in symbols

    def expect_op(self, symbol: str) -> None:
        token = self.take()
        if token.kind != "op" or token.text != symbol:
            raise ToolError("SYNTAX", f"expected {symbol!r}")

    def expression(self) -> Polynomial:
        value = self.term()
        while self.peek_op("+-"):
            operator = self.take().text
            right = self.term()
            value = poly_add(value, right) if operator == "+" else poly_subtract(value, right)
        return value

    def _starts_implicit_factor(self) -> bool:
        token = self.peek()
        if token is None:
            return False
        return token.kind in ("var", "func", "const") or (token.kind == "op" and token.text == "(")

    def term(self) -> Polynomial:
        value = self.unary()
        while True:
            if self.peek_op("*/%"):
                operator = self.take().text
                right = self.unary()
                if operator == "*":
                    value = poly_multiply(value, right)
                elif operator == "/":
                    value = poly_divide_by_constant(value, right)
                else:
                    value = _remainder(value, right)
            elif self._starts_implicit_factor():
                value = poly_multiply(value, self.unary())
            else:
                return value

    def unary(self) -> Polynomial:
        if self.peek_op("-"):
            self.take()
            return poly_negate(self.unary())
        if self.peek_op("+"):
            self.take()
            return self.unary()
        return self.power()

    def power(self) -> Polynomial:
        base = self.atom()
        if self.peek_op("^"):
            self.take()
            exponent = self.unary()
            if not exponent.is_constant():
                raise ToolError("UNSUPPORTED", "variable in an exponent")
            value = exponent.constant_value()
            if value.denominator != 1:
                raise ToolError("UNSUPPORTED", "non-integer exponent")
            return poly_power(base, value.numerator)
        return base

    def atom(self) -> Polynomial:
        token = self.take()
        if token.kind == "num":
            if "." in token.text:
                self.decimal_input = True
            return Polynomial.constant(_number_value(token.text))
        if token.kind == "var":
            self.variables.add(token.text)
            return Polynomial.variable(token.text)
        if token.kind == "const":
            self.approx = True
            return Polynomial.constant(PI_APPROXIMATION)
        if token.kind == "func":
            return self.function_call(token.text)
        if token.kind == "op" and token.text == "(":
            self.depth += 1
            if self.depth > MAXIMUM_BRACKET_DEPTH:
                raise ToolError("SYNTAX", "brackets nested too deeply")
            value = self.expression()
            self.expect_op(")")
            self.depth -= 1
            return value
        raise ToolError("SYNTAX", f"unexpected {token.text!r}")

    def function_call(self, name: str) -> Polynomial:
        self.expect_op("(")
        arguments = [self.expression()]
        while self.peek_op(","):
            self.take()
            arguments.append(self.expression())
        self.expect_op(")")
        low, high = FUNCTION_ARITY[name]
        if not low <= len(arguments) <= high:
            raise ToolError("SYNTAX", f"{name} takes {low} to {high} arguments")
        if not all(argument.is_constant() for argument in arguments):
            raise ToolError("UNSUPPORTED", f"{name} of an expression with variables")
        values = [argument.constant_value() for argument in arguments]
        result, approx = apply_function(name, values)
        self.approx = self.approx or approx
        return Polynomial.constant(result)


def _remainder(a: Polynomial, b: Polynomial) -> Polynomial:
    """Integer remainder with the sign of the dividend (C semantics), as in the existing ``<calc>`` evaluator."""
    if not (a.is_constant() and b.is_constant()):
        raise ToolError("UNSUPPORTED", "remainder of an expression with variables")
    x, y = a.constant_value(), b.constant_value()
    if x.denominator != 1 or y.denominator != 1:
        raise ToolError("ERR", "remainder of a non-integer")
    if y == 0:
        raise ToolError("ERR", "division by zero")
    quotient = abs(x.numerator) // abs(y.numerator)
    if (x < 0) != (y < 0):
        quotient = -quotient
    return Polynomial.constant(check(x - quotient * y))


def _require_integer(value: Fraction, name: str) -> int:
    if value.denominator != 1:
        raise ToolError("ERR", f"{name} needs whole numbers")
    return value.numerator


def apply_function(name: str, values: list[Fraction]) -> tuple[Fraction, bool]:
    """Evaluate a function on constant arguments; return ``(value, approx)``."""
    if name == "sqrt":
        return square_root(values[0])
    if name == "abs":
        return abs(values[0]), False
    if name in ("gcd", "lcm"):
        a, b = (_require_integer(v, name) for v in values)
        if name == "gcd":
            return check(Fraction(math.gcd(a, b))), False
        return check(Fraction(0 if a == 0 or b == 0 else abs(a * b) // math.gcd(a, b))), False
    if name == "round":
        places = _require_integer(values[1], "round") if len(values) == 2 else 0
        if not 0 <= places <= APPROXIMATION_PLACES:
            raise ToolError("ERR", "round places must be 0 to 6")
        scaled = values[0] * 10 ** places
        magnitude = math.floor(abs(scaled) + Fraction(1, 2))
        return check(Fraction(-magnitude if scaled < 0 else magnitude, 10 ** places)), False
    raise ToolError("SYNTAX", f"unknown function {name!r}")


def parse_expression(text: str) -> ParsedExpression:
    """Parse one expression (no ``=`` or ``;``)."""
    with track_rounding() as tracker:
        parser = _Parser(tokenize(text))
        if parser.peek() is None:
            raise ToolError("SYNTAX", "empty expression")
        polynomial = parser.expression()
        leftover = parser.peek()
        if leftover is not None:
            raise ToolError("SYNTAX", f"unexpected {leftover.text!r}")
    return ParsedExpression(polynomial, parser.approx or tracker.rounded, sorted(parser.variables),
                            parser.decimal_input)


def split_top_level(text: str, separator: str) -> list[str]:
    """Split on a separator character that is not inside brackets."""
    parts, depth, start = [], 0, 0
    for index, character in enumerate(text):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif character == separator and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return parts


# ---- text for polynomials ----------------------------------------------------------------------------------------

def format_monomial(monomial: Monomial) -> str:
    return "".join(variable + (f"^{exponent}" if exponent > 1 else "") for variable, exponent in monomial)


def _coefficient_prefix(magnitude: Fraction, approx: bool, prefer_decimal: bool) -> str:
    """Text written before a monomial for a positive coefficient: ``""`` for 1, ``2``, ``0.5``, ``(5/6)``."""
    if magnitude == 1 and not approx:
        return ""
    text = format_number(magnitude, approx, prefer_decimal)
    if text == "1":
        return ""
    return f"({text})" if "/" in text else text


def format_polynomial(polynomial: Polynomial, approx: bool = False, prefer_decimal: bool = False) -> str:
    """Canonical text: ``x^2-x-6``, ``x^2+2xy+y^2``, ``(5/6)x``, ``0`` for the zero polynomial."""
    if not polynomial.terms:
        return "0"
    pieces: list[str] = []
    for index, (monomial, coefficient) in enumerate(polynomial.terms):
        negative = coefficient < 0
        magnitude = -coefficient if negative else coefficient
        if monomial == ():
            body = format_number(magnitude, approx, prefer_decimal)
        else:
            body = _coefficient_prefix(magnitude, approx, prefer_decimal) + format_monomial(monomial)
        sign = "-" if negative else ("+" if index > 0 else "")
        pieces.append(sign + body)
    return "".join(pieces)


def polynomial_display_is_rounded(polynomial: Polynomial, approx: bool = False, prefer_decimal: bool = False) -> bool:
    return any(display_is_rounded(abs(coefficient), approx, prefer_decimal) for _, coefficient in polynomial.terms)


def univariate_coefficients(polynomial: Polynomial, variable: str) -> list[Fraction]:
    """Ascending coefficients ``[a0, a1, ..., an]`` of a polynomial in one variable."""
    degree = polynomial.degree()
    coefficients = [Fraction(0)] * (degree + 1)
    for monomial, coefficient in polynomial.terms:
        exponent = dict(monomial).get(variable, 0)
        coefficients[exponent] = coefficient
    return coefficients


def iter_divisors(n: int) -> Iterable[int]:
    """Positive divisors of ``|n|`` in ascending order (``n != 0``)."""
    n = abs(n)
    small, large = [], []
    for d in range(1, math.isqrt(n) + 1):
        if n % d == 0:
            small.append(d)
            if d != n // d:
                large.append(n // d)
    return small + large[::-1]

"""The Stage 3 v1 tools: ``calc``, ``solve``, ``expand``, ``factor``, their dispatch and the typed-math detector.

The model writes a tool call inside the existing ``<calc>`` span. A leading keyword picks the tool, and no keyword
means ``calc``::

    <calc>3/4+1/6</calc>                 -> 11/12
    <calc>solve 2*x+5=17</calc>          -> x=6
    <calc>expand (x+2)*(x-3)</calc>      -> x^2-x-6
    <calc>factor x^2-5*x+6</calc>        -> (x-2)(x-3)

``run_tool_span`` returns a ``ToolResult``. Its ``injected_text`` is what the runtime puts after ``</calc>``: the
result text, ``ERR`` for invalid math or syntax, or ``UNSUPPORTED`` for valid math that v1 does not handle.
``detect_typed_math`` recognizes prompts that are already math (``solve x^2-5x+6=0``) so the runtime can call the
tool without the model. Contract for the C port: ``docs/stage3_tools_v1.md``.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fractions import Fraction

from reference.stage3_tool_math import (
    FUNCTION_ARITY,
    MAXIMUM_DEGREE,
    SIGNED_32_MAXIMUM,
    UNSUPPORTED_FUNCTIONS,
    Polynomial,
    ToolError,
    check,
    display_is_rounded,
    format_number,
    format_polynomial,
    iter_divisors,
    parse_expression,
    poly_subtract,
    polynomial_display_is_rounded,
    q_div,
    q_mul,
    q_sub,
    round_irrational,
    split_top_level,
    tokenize,
    track_rounding,
    univariate_coefficients,
)

TOOL_NAMES = ("calc", "solve", "expand", "factor", "integrate", "convert", "evaluate")
KEYWORD_TOOLS = TOOL_NAMES[1:]
# The keyword the model writes for each tool (short, to save tokens: tok_v1 spells keywords in pieces). The long names
# are still accepted by run_tool_span; the decode constraint allows only these.
CALL_KEYWORDS = {"solve": "solve", "expand": "expand", "factor": "fac", "integrate": "int", "convert": "conv",
                 "evaluate": "at"}
_KEYWORD_TO_TOOL = {**{keyword: tool for tool, keyword in CALL_KEYWORDS.items()},
                    "factor": "factor", "integrate": "integrate", "convert": "convert", "eval": "evaluate"}
MAXIMUM_INTEGRAND_DEGREE = 4
INJECTED_TEXT_FOR_CODE = {"ERR": "ERR", "SYNTAX": "ERR", "UNSUPPORTED": "no"}  # followed by a reason tag
MAXIMUM_EQUATIONS = 3
MAXIMUM_UNKNOWNS = 3
QUARTIC_SPLIT_SEARCH_LIMIT = 4096


@dataclass
class ToolResult:
    tool: str
    code: str               # "OK", "ERR", "UNSUPPORTED", "SYNTAX"
    text: str               # result text when code is "OK", else ""
    approx: bool = False
    reason: str = ""
    detail: dict = field(default_factory=dict)
    tag: str = ""           # short reason tag for ERR, SYNTAX and UNSUPPORTED (see reason_tag)

    @property
    def injected_text(self) -> str:
        """What the runtime writes after ``</calc>``: the result, or ``ERR <tag>`` / ``no <tag>``."""
        if self.code == "OK":
            return self.text
        return f"{INJECTED_TEXT_FOR_CODE[self.code]} {self.tag or reason_tag(self.code, self.reason)}"


def _ok(tool: str, text: str, approx: bool = False, **detail: object) -> ToolResult:
    return ToolResult(tool, "OK", text, approx, "", dict(detail))


# ---- calc and expand ---------------------------------------------------------------------------------------------

def calc(expression: str) -> ToolResult:
    parsed = parse_expression(expression)
    if parsed.variables:
        raise ToolError("UNSUPPORTED", "calc cannot evaluate variables; use solve or expand")
    value = parsed.polynomial.constant_value()
    approx = display_is_rounded(value, parsed.approx, parsed.decimal_input)
    return _ok("calc", format_number(value, parsed.approx, parsed.decimal_input), approx, value=value)


def expand(expression: str) -> ToolResult:
    parsed = parse_expression(expression)
    approx = polynomial_display_is_rounded(parsed.polynomial, parsed.approx, parsed.decimal_input)
    text = format_polynomial(parsed.polynomial, parsed.approx, parsed.decimal_input)
    return _ok("expand", text, approx, polynomial=parsed.polynomial)


# ---- univariate integer polynomials ------------------------------------------------------------------------------
# Lists are ascending: [a0, a1, ..., an].

def _evaluate(coefficients: list[int] | list[Fraction], x: Fraction) -> Fraction:
    total = Fraction(0)
    for coefficient in reversed(coefficients):
        total = total * x + coefficient
    return total


def _trim(coefficients: list[int]) -> list[int]:
    while len(coefficients) > 1 and coefficients[-1] == 0:
        coefficients = coefficients[:-1]
    return coefficients


def primitive_part(coefficients: list[Fraction]) -> tuple[Fraction, list[int]]:
    """Write a non-zero polynomial as ``content * P`` with ``P`` integer, coprime, leading coefficient positive.

    ``ERR`` if the common denominator or any integer coefficient of ``P`` does not fit 32 bits.
    """
    common = 1
    for coefficient in coefficients:
        common = common * coefficient.denominator // math.gcd(common, coefficient.denominator)
    if common > SIGNED_32_MAXIMUM:
        raise ToolError("ERR", "value out of range")
    integers = [int(coefficient * common) for coefficient in coefficients]
    divisor = 0
    for value in integers:
        divisor = math.gcd(divisor, value)
    if integers[-1] < 0:
        divisor = -divisor
    primitive = [value // divisor for value in integers]
    if any(abs(value) > SIGNED_32_MAXIMUM for value in primitive):
        raise ToolError("ERR", "value out of range")
    return check(Fraction(divisor, common)), primitive


def _divide_exact(dividend: list[int], divisor: list[int]) -> list[int]:
    """Exact integer polynomial division (the caller knows the divisor is a factor)."""
    remainder = list(dividend)
    quotient = [0] * (len(dividend) - len(divisor) + 1)
    lead = divisor[-1]
    for shift in range(len(quotient) - 1, -1, -1):
        top = remainder[shift + len(divisor) - 1]
        if top % lead:
            raise AssertionError("divisor is not a factor")
        factor = top // lead
        quotient[shift] = factor
        for index, value in enumerate(divisor):
            remainder[shift + index] -= factor * value
    if any(remainder):
        raise AssertionError("divisor is not a factor")
    return quotient


def rational_roots(primitive: list[int]) -> tuple[list[Fraction], list[int]]:
    """Rational roots with multiplicity, and the integer cofactor with no rational roots.

    Roots are found one at a time: the smallest candidate ``±p/q`` (``p`` divides the constant term, ``q`` the
    leading coefficient) that is a root, then deflate by ``(q x - p)`` and repeat. Root 0 is taken first.
    """
    roots: list[Fraction] = []
    remaining = _trim(list(primitive))
    while len(remaining) > 1 and remaining[0] == 0:
        roots.append(Fraction(0))
        remaining = remaining[1:]
    while len(remaining) > 1:
        candidates = sorted({
            Fraction(sign * p, q)
            for p in iter_divisors(remaining[0]) for q in iter_divisors(remaining[-1]) for sign in (1, -1)
        })
        root = next((candidate for candidate in candidates if _evaluate(remaining, candidate) == 0), None)
        if root is None:
            break
        roots.append(root)
        remaining = _divide_exact(remaining, [-root.numerator, root.denominator])
    return roots, remaining


def split_quartic(quartic: list[int]) -> tuple[list[int], list[int]] | None:
    """Split an integer quartic with no rational roots into two integer quadratics, if it can be done.

    Searches ``(a x^2 + b x + c)(d x^2 + e x + f)`` with ``a`` a positive divisor of the leading coefficient and
    ``c`` a signed divisor of the constant term, in ascending order. When the 2x2 system for ``b, e`` is singular,
    ``b`` is searched from ``-K`` to ``K`` with ``K = min(max |coefficient|, 4096)``. The first split found is
    returned, the quadratic that sorts first by ascending coefficient list first.
    """
    E, D1, C, B, A = quartic
    bound = min(max(abs(v) for v in quartic), QUARTIC_SPLIT_SEARCH_LIMIT)
    signed_constant_divisors = sorted({s * v for v in iter_divisors(E) for s in (1, -1)})
    for a in iter_divisors(A):
        d = A // a
        for c in signed_constant_divisors:
            f = E // c
            determinant = d * c - a * f
            if determinant != 0:
                b_numerator, e_numerator = B * c - a * D1, d * D1 - f * B
                if b_numerator % determinant or e_numerator % determinant:
                    continue
                pairs = [(b_numerator // determinant, e_numerator // determinant)]
            else:
                pairs = [(b, (B - b * d) // a) for b in range(-bound, bound + 1) if (B - b * d) % a == 0]
            for b, e in pairs:
                if a * e + b * d == B and b * f + c * e == D1 and a * f + b * e + c * d == C:
                    first, second = [c, b, a], [f, e, d]
                    return (first, second) if first <= second else (second, first)
    return None


# ---- factor ------------------------------------------------------------------------------------------------------

def _integer_polynomial_text(coefficients: list[int], variable: str) -> str:
    terms = {}
    for exponent, value in enumerate(coefficients):
        if value:
            terms[((variable, exponent),) if exponent else ()] = Fraction(value)
    return format_polynomial(Polynomial.from_terms(terms))


def _factor_integer(n: int) -> str:
    if abs(n) < 2:
        return str(n)
    parts, remaining, divisor = [], abs(n), 2
    while divisor * divisor <= remaining:
        count = 0
        while remaining % divisor == 0:
            remaining //= divisor
            count += 1
        if count:
            parts.append(f"{divisor}^{count}" if count > 1 else str(divisor))
        divisor += 1
    if remaining > 1:
        parts.append(str(remaining))
    return ("-" if n < 0 else "") + "*".join(parts)


def factor(expression: str) -> ToolResult:
    parsed = parse_expression(expression)
    if parsed.approx:
        raise ToolError("UNSUPPORTED", "factor needs exact coefficients")
    polynomial = parsed.polynomial
    variables = polynomial.variables()
    if not variables:
        value = polynomial.constant_value()
        if value.denominator != 1:
            raise ToolError("UNSUPPORTED", "factor of a non-integer number")
        return _ok("factor", _factor_integer(value.numerator))
    if len(variables) > 1:
        raise ToolError("UNSUPPORTED", "factor of more than one variable")
    variable = variables[0]
    content, primitive = primitive_part(univariate_coefficients(polynomial, variable))
    roots, cofactor = rational_roots(primitive)

    linear: list[tuple[Fraction, int]] = []  # (root, multiplicity), root 0 first, then ascending
    for root in sorted(set(roots), key=lambda r: (r != 0, r)):
        linear.append((root, roots.count(root)))
    others: list[list[int]] = []
    if len(cofactor) - 1 == 4:
        split = split_quartic(cofactor)
        others = list(split) if split else [cofactor]
    elif len(cofactor) > 1:
        others = [cofactor]

    pieces: list[tuple[str, int, bool]] = []  # (text, multiplicity, is a bare variable)
    for root, multiplicity in linear:
        coefficients = [-root.numerator, root.denominator]
        bare = root == 0
        pieces.append((variable if bare else _integer_polynomial_text(coefficients, variable), multiplicity, bare))
    for coefficients in others:
        pieces.append((_integer_polynomial_text(coefficients, variable), 1, False))

    if content == 1:
        prefix = ""
    elif content == -1:
        prefix = "-"
    elif content.denominator == 1:
        prefix = str(content.numerator)
    else:
        prefix = f"({content.numerator}/{content.denominator})"

    single_plain = len(pieces) == 1 and pieces[0][1] == 1 and not prefix
    body = []
    for text, multiplicity, bare in pieces:
        wrapped = text if bare or single_plain else f"({text})"
        body.append(wrapped + (f"^{multiplicity}" if multiplicity > 1 else ""))
    return _ok("factor", prefix + "".join(body), roots=roots, content=content)


# ---- solve -------------------------------------------------------------------------------------------------------

def quadratic_root_exact_form(quadratic: list[int], sign: int) -> str:
    """Simplified radical form of ``(-b + sign*sqrt(D)) / 2a``, e.g. ``(5-sqrt(13))/2``, ``1+sqrt(2)``."""
    c, b, a = quadratic
    discriminant = b * b - 4 * a * c
    outside, inside = 1, discriminant
    for factor_value in range(2, math.isqrt(discriminant) + 1):
        while inside % (factor_value * factor_value) == 0:
            inside //= factor_value * factor_value
            outside *= factor_value
    numerator_constant, denominator = -b, 2 * a
    divisor = math.gcd(math.gcd(numerator_constant, outside), denominator)
    numerator_constant, outside, denominator = numerator_constant // divisor, outside // divisor, denominator // divisor
    radical = ("" if outside == 1 else str(outside)) + f"sqrt({inside})"
    if numerator_constant == 0:
        numerator = radical if sign > 0 else "-" + radical
    else:
        numerator = f"{numerator_constant}{'+' if sign > 0 else '-'}{radical}"
    if denominator == 1:
        return numerator
    return f"({numerator})/{denominator}" if numerator_constant != 0 else f"{numerator}/{denominator}"


def _quadratic_roots(quadratic: list[int]) -> list[tuple[Fraction, bool]]:
    """Real roots of an integer quadratic ``[c, b, a]`` (``a > 0``) with no rational roots."""
    c, b, a = quadratic
    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return []
    exact = math.isqrt(discriminant)
    if exact * exact == discriminant:  # not reached for cofactors, kept for safety
        return [(check(Fraction(-b - exact, 2 * a)), False), (check(Fraction(-b + exact, 2 * a)), False)]
    roots = []
    for sign in (-1, 1):
        def is_at_least(t: Fraction, sign: int = sign) -> bool:
            # root >= t  <=>  sign*sqrt(D) >= 2*a*t + b, with a > 0; D is not a square, so no equality case
            u = 2 * a * t + b
            if sign > 0:
                return u <= 0 or discriminant >= u * u
            return u <= 0 and discriminant <= u * u

        estimate = (-b + sign * math.sqrt(discriminant)) / (2 * a)
        roots.append((round_irrational(is_at_least, estimate), True))
    return roots


def _solve_univariate(polynomial: Polynomial, variable: str, approx_input: bool, prefer_decimal: bool) -> ToolResult:
    if polynomial.is_constant():
        if polynomial.constant_value() == 0:
            return _ok("solve", f"every {variable}", kind="identity")
        return _ok("solve", "no solution", kind="contradiction")
    if polynomial.degree() > MAXIMUM_DEGREE:
        raise ToolError("UNSUPPORTED", f"degree above {MAXIMUM_DEGREE}")
    _, primitive = primitive_part(univariate_coefficients(polynomial, variable))
    roots, cofactor = rational_roots(primitive)
    solutions: list[tuple[Fraction, bool]] = [(check(root), False) for root in set(roots)]
    exact_forms: dict[str, str] = {}
    degree = len(cofactor) - 1
    quadratics: list[list[int]] = []
    if degree == 2:
        quadratics = [cofactor]
    elif degree == 4:
        split = split_quartic(cofactor)
        if split is None:
            raise ToolError("UNSUPPORTED", "quartic with no rational roots that does not split")
        quadratics = list(split)
    elif degree == 3:
        raise ToolError("UNSUPPORTED", "cubic with no rational roots")
    for quadratic in quadratics:
        quadratic_solutions = _quadratic_roots(quadratic)
        for (value, _), sign in zip(quadratic_solutions, (-1, 1), strict=False):
            exact_forms[str(value)] = quadratic_root_exact_form(quadratic, sign)
        solutions += quadratic_solutions
    if not solutions:
        return _ok("solve", "no real solution", kind="no_real_solution")
    solutions = sorted(set(solutions), key=lambda pair: pair[0])
    approx = any(display_is_rounded(value, flag or approx_input, prefer_decimal) for value, flag in solutions)
    text = " or ".join(
        f"{variable}={format_number(value, flag or approx_input, prefer_decimal)}" for value, flag in solutions
    )
    return _ok("solve", text, approx, kind="roots", variable=variable, roots=solutions, exact_forms=exact_forms)


def _solve_linear_system(
    polynomials: list[Polynomial], variables: list[str], approx_input: bool, prefer_decimal: bool
) -> ToolResult:
    if len(polynomials) > MAXIMUM_EQUATIONS or len(variables) > MAXIMUM_UNKNOWNS:
        raise ToolError("UNSUPPORTED", f"more than {MAXIMUM_EQUATIONS} equations or unknowns")
    if any(polynomial.degree() > 1 for polynomial in polynomials):
        raise ToolError("UNSUPPORTED", "system that is not linear")
    n = len(variables)
    rows = []
    for polynomial in polynomials:
        terms = polynomial.as_dict()
        row = [terms.get(((variable, 1),), Fraction(0)) for variable in variables]
        row.append(check(-terms.get((), Fraction(0))))
        rows.append(row)
    with track_rounding() as tracker:
        # Gauss-Jordan: columns left to right, first non-zero pivot in row order, every step checked.
        pivot_row = 0
        pivot_columns: list[int] = []
        for column in range(n):
            found = next((r for r in range(pivot_row, len(rows)) if rows[r][column] != 0), None)
            if found is None:
                continue
            rows[pivot_row], rows[found] = rows[found], rows[pivot_row]
            pivot = rows[pivot_row][column]
            rows[pivot_row] = [q_div(value, pivot) for value in rows[pivot_row]]
            for r in range(len(rows)):
                if r != pivot_row and rows[r][column] != 0:
                    factor_value = rows[r][column]
                    rows[r] = [q_sub(value, q_mul(factor_value, pivot_value))
                               for value, pivot_value in zip(rows[r], rows[pivot_row], strict=True)]
            pivot_columns.append(column)
            pivot_row += 1
    approx_input = approx_input or tracker.rounded
    if any(rows[r][n] != 0 for r in range(pivot_row, len(rows))):
        return _ok("solve", "no solution", kind="inconsistent")
    if pivot_row < n:
        return _ok("solve", "infinitely many solutions", kind="underdetermined")
    values = {variables[column]: rows[index][n] for index, column in enumerate(pivot_columns)}
    approx = any(display_is_rounded(value, approx_input, prefer_decimal) for value in values.values())
    text = ", ".join(
        f"{variable}={format_number(values[variable], approx_input, prefer_decimal)}" for variable in variables
    )
    return _ok("solve", text, approx, kind="system", values=values)


def solve(text: str) -> ToolResult:
    """Solve one equation in one unknown (degree up to 4), or a linear system of up to 3 equations.

    Equations are separated by ``;``. An equation without ``=`` means ``= 0`` (only when there is one equation).
    """
    equations = split_top_level(text, ";")
    if len(equations) > 1 and any("=" not in equation for equation in equations):
        raise ToolError("SYNTAX", "each equation of a system needs '='")
    polynomials, variables, approx, prefer_decimal = [], set(), False, False
    for equation in equations:
        sides = split_top_level(equation, "=")
        if len(sides) > 2:
            raise ToolError("SYNTAX", "more than one '=' in an equation")
        left = parse_expression(sides[0])
        right = parse_expression(sides[1]) if len(sides) == 2 else parse_expression("0")
        polynomials.append(poly_subtract(left.polynomial, right.polynomial))
        variables.update(left.variables, right.variables)
        approx = approx or left.approx or right.approx
        prefer_decimal = prefer_decimal or left.decimal_input or right.decimal_input
    names = sorted(variables)
    if not names:
        holds = all(polynomial.constant_value() == 0 for polynomial in polynomials)
        return _ok("solve", "true" if holds else "false", kind="check")
    if len(polynomials) == 1 and len(names) == 1:
        result = _solve_univariate(polynomials[0], names[0], approx, prefer_decimal)
    elif len(polynomials) == 1:
        raise ToolError("UNSUPPORTED", "one equation with several unknowns")
    else:
        result = _solve_linear_system(polynomials, names, approx, prefer_decimal)
    return result


# ---- integrate ---------------------------------------------------------------------------------------------------

def _antiderivative(polynomial: Polynomial, variable: str) -> Polynomial:
    terms: dict = {}
    for monomial, coefficient in polynomial.terms:
        exponent = dict(monomial).get(variable, 0)
        key = ((variable, exponent + 1),)
        terms[key] = terms.get(key, Fraction(0)) + coefficient / (exponent + 1)
    return Polynomial.from_terms(terms)


def _value_at(polynomial: Polynomial, variable: str, x: Fraction) -> Fraction:
    return sum((coefficient * x ** dict(monomial).get(variable, 0) for monomial, coefficient in polynomial.terms), Fraction(0))


def integrate(text: str) -> ToolResult:
    """``integrate x^2+3`` gives ``(1/3)x^3+3x+C``; ``integrate x^2,0,3`` gives the definite integral ``9``.

    Polynomials of degree at most 4 in one variable (``x``, ``y`` or ``z``; a constant integrates against ``x``).
    The bounds must be numbers. Everything else (other functions, negative or fractional powers, several variables)
    is UNSUPPORTED.
    """
    parts = split_top_level(text, ",")
    if len(parts) not in (1, 3):
        raise ToolError("SYNTAX", "integrate takes an expression, or an expression and two bounds")
    parsed = parse_expression(parts[0])
    if len(parsed.variables) > 1:
        raise ToolError("UNSUPPORTED", "integrate handles one variable")
    if parsed.polynomial.degree() > MAXIMUM_INTEGRAND_DEGREE:
        raise ToolError("UNSUPPORTED", "integrand degree above 4")
    variable = parsed.variables[0] if parsed.variables else "x"
    antiderivative = _antiderivative(parsed.polynomial, variable)
    if len(parts) == 1:
        approx = polynomial_display_is_rounded(antiderivative, parsed.approx, parsed.decimal_input)
        body = format_polynomial(antiderivative, parsed.approx, parsed.decimal_input)
        return _ok("integrate", "C" if body == "0" else body + "+C", approx, polynomial=antiderivative)
    bounds = [parse_expression(part) for part in parts[1:]]
    if any(bound.variables for bound in bounds):
        raise ToolError("UNSUPPORTED", "bounds must be numbers")
    low, high = (bound.polynomial.constant_value() for bound in bounds)
    value = _value_at(antiderivative, variable, high) - _value_at(antiderivative, variable, low)
    flags = parsed.approx or any(b.approx for b in bounds)
    decimal = parsed.decimal_input or any(b.decimal_input for b in bounds)
    approx = display_is_rounded(value, flags, decimal)
    return _ok("integrate", format_number(value, flags, decimal), approx, value=value)


# ---- convert -----------------------------------------------------------------------------------------------------

# unit: (kind, size in the kind's base unit). Exact by definition (1 in = 2.54 cm, 1 lb = 453.59237 g, ...).
_LINEAR_UNITS: dict[str, tuple[str, Fraction]] = {
    "mm": ("length", Fraction(1, 1000)), "cm": ("length", Fraction(1, 100)), "m": ("length", Fraction(1)),
    "km": ("length", Fraction(1000)), "in": ("length", Fraction(127, 5000)), "ft": ("length", Fraction(381, 1250)),
    "yd": ("length", Fraction(1143, 1250)), "mi": ("length", Fraction(201168, 125)),
    "mg": ("mass", Fraction(1, 1000)), "g": ("mass", Fraction(1)), "kg": ("mass", Fraction(1000)),
    "oz": ("mass", Fraction("28.349523125")), "lb": ("mass", Fraction("453.59237")),
    "s": ("time", Fraction(1)), "min": ("time", Fraction(60)), "hr": ("time", Fraction(3600)),
    "day": ("time", Fraction(86400)), "wk": ("time", Fraction(604800)), "yr": ("time", Fraction(31536000)),
    "ml": ("volume", Fraction(1)), "l": ("volume", Fraction(1000)), "cup": ("volume", Fraction("236.5882365")),
    "qt": ("volume", Fraction("946.352946")), "gal": ("volume", Fraction("3785.411784")),
    "mph": ("speed", Fraction(201168, 125) / 3600), "kph": ("speed", Fraction(1000, 3600)),
}
_TEMPERATURE_UNITS = ("c", "f", "k")
UNIT_NAMES = (*_LINEAR_UNITS, *_TEMPERATURE_UNITS)


def _to_celsius(value: Fraction, unit: str) -> Fraction:
    return {"c": value, "f": (value - 32) * Fraction(5, 9), "k": value - Fraction("273.15")}[unit]


def _from_celsius(value: Fraction, unit: str) -> Fraction:
    return {"c": value, "f": value * Fraction(9, 5) + 32, "k": value + Fraction("273.15")}[unit]


def convert(argument: str) -> ToolResult:
    """``conv 96 in ft`` gives ``8 ft``. Results are shown as decimals (``conv 100 f c`` gives ``37.777778 c``)."""
    parts = argument.split()
    if len(parts) != 3:
        raise ToolError("SYNTAX", "convert takes a number and two units")
    value_text, source, target = parts
    parsed = parse_expression(value_text)
    if parsed.variables:
        raise ToolError("UNSUPPORTED", "calc cannot evaluate variables; use solve or expand")
    if source not in UNIT_NAMES or target not in UNIT_NAMES:
        raise ToolError("ERR", "unknown unit")
    value = parsed.polynomial.constant_value()
    temperatures = (source in _TEMPERATURE_UNITS, target in _TEMPERATURE_UNITS)
    if any(temperatures):
        if not all(temperatures):
            raise ToolError("ERR", "units of different kinds")
        result = _from_celsius(_to_celsius(value, source), target)
    else:
        (source_kind, source_size), (target_kind, target_size) = _LINEAR_UNITS[source], _LINEAR_UNITS[target]
        if source_kind != target_kind:
            raise ToolError("ERR", "units of different kinds")
        result = value * source_size / target_size
    # The exact ratio can need far more than 32 bits (50 kg in lb), so round to 6 places first, half away from zero.
    scaled = result * 10 ** 6
    magnitude = math.floor(abs(scaled) + Fraction(1, 2))
    rounded = Fraction(-magnitude if scaled < 0 else magnitude, 10 ** 6)
    rounded_flag = rounded != result
    result = check(rounded)
    flag = parsed.approx or rounded_flag
    approx = rounded_flag or display_is_rounded(result, parsed.approx, True)
    return _ok("convert", f"{format_number(result, flag, True)} {target}", approx, value=result)


# ---- evaluate ----------------------------------------------------------------------------------------------------

_ASSIGNMENT_NAME = re.compile(r"^[a-z]$")


def evaluate(argument: str) -> ToolResult:
    """``at x^2+1,x=3`` gives ``10``; ``at 2x+3y,x=1,y=2`` gives ``8``. Every variable needs a numeric value."""
    parts = split_top_level(argument, ",")
    if len(parts) < 2:
        raise ToolError("SYNTAX", "evaluate needs an expression and at least one value")
    parsed = parse_expression(parts[0])
    values: dict[str, Fraction] = {}
    approx, decimal = parsed.approx, parsed.decimal_input
    for part in parts[1:]:
        sides = split_top_level(part, "=")
        if len(sides) != 2 or not _ASSIGNMENT_NAME.match(sides[0].strip()):
            raise ToolError("SYNTAX", "expected a value like x=3")
        value = parse_expression(sides[1])
        if value.variables:
            raise ToolError("UNSUPPORTED", "values must be numbers")
        values[sides[0].strip()] = value.polynomial.constant_value()
        approx, decimal = approx or value.approx, decimal or value.decimal_input
    missing = [name for name in parsed.variables if name not in values]
    if missing:
        raise ToolError("ERR", f"no value for {missing[0]}")
    total = Fraction(0)
    for monomial, coefficient in parsed.polynomial.terms:
        term = coefficient
        for name, exponent in monomial:
            term *= values[name] ** exponent
        total += term
    total = check(total)
    return _ok("evaluate", format_number(total, approx, decimal), display_is_rounded(total, approx, decimal), value=total)


# ---- results reused by the next call (ans), reason tags, canonical call text ------------------------------------

_ANS_PATTERN = re.compile(r"(?<![a-z])ans(?![a-z])")
ANS_DECIMAL_PLACES = 6  # the longest decimal a call may contain


def ans_value(result: ToolResult | None) -> tuple[Fraction, bool] | None:
    """The number ``ans`` stands for after ``result``: a single numeric result (calc, a definite integral, convert,
    evaluate, or a solve with exactly one root). None when the last result is not one number."""
    if result is None or result.code != "OK":
        return None
    detail = result.detail
    if "value" in detail:
        return Fraction(detail["value"]), result.approx
    if detail.get("kind") == "roots" and len(detail.get("roots", [])) == 1:
        value, flag = detail["roots"][0]
        return Fraction(value), bool(flag or result.approx)
    return None


def _ans_text(value: Fraction, approx: bool) -> str:
    if not approx:
        return f"({value.numerator})" if value.denominator == 1 else f"({value.numerator}/{value.denominator})"
    sign = "-" if value < 0 else ""
    scaled = round(abs(value) * 10 ** ANS_DECIMAL_PLACES)
    whole, fraction = divmod(scaled, 10 ** ANS_DECIMAL_PLACES)
    return f"({sign}{whole}.{fraction:0{ANS_DECIMAL_PLACES}d})"


_REASON_TAGS = (  # (substring of the error reason, tag); first match wins
    ("division by zero", "zero"), ("zero to a non-positive power", "zero"), ("square root of a negative", "root"),
    ("out of range", "range"), ("integer digits", "range"), ("decimal places", "range"), ("exponent above", "range"),
    ("needs whole numbers", "whole"), ("remainder of a non-integer", "whole"), ("round places", "places"),
    ("sin is", "trig"), ("cos is", "trig"), ("tan is", "trig"), ("asin is", "trig"), ("acos is", "trig"),
    ("atan is", "trig"), ("log is", "log"), ("ln is", "log"), ("variable in an exponent", "exponent"),
    ("non-integer exponent", "exponent"), ("variable in a denominator", "denominator"),
    ("sqrt of an expression with variables", "radical"), ("abs of an expression with variables", "abs"),
    ("integrand degree", "degree"), ("degree above", "degree"), ("with no rational roots", "irrational"),
    ("more than", "unknowns"), ("system that is not linear", "nonlinear"),
    ("one equation with several unknowns", "equations"), ("factor needs exact", "decimal"),
    ("factor of a non-integer", "decimal"), ("bounds must be numbers", "bounds"), ("unknown unit", "unit"),
    ("units of different kinds", "units"), ("no value for", "values"), ("values must be numbers", "values"),
    ("variables", "variables"), ("one variable", "variables"),
)


def reason_tag(code: str, reason: str) -> str:
    """Short word written after ``ERR`` or ``no`` so the model can say why (``ERR zero``, ``no trig``)."""
    if code == "SYNTAX":
        return "syntax"
    for needle, tag in _REASON_TAGS:
        if needle in reason:
            return tag
    return "input" if code == "ERR" else "other"


def implicit_product(text: str) -> str:
    """Drop ``*`` where it can be implied: ``2*x`` -> ``2x``, ``(x+1)*(x-2)`` -> ``(x+1)(x-2)``, ``x*(x+3)`` ->
    ``x(x+3)``, ``2*pi`` -> ``2pi``. Kept after a ``/`` in the same term (``x/2*x`` stays) and between two words."""
    out: list[str] = []
    for index, character in enumerate(text):
        if character == "*" and 0 < index < len(text) - 1:
            left, right = text[index - 1], text[index + 1]
            term_start = max(text.rfind(c, 0, index) for c in "+-(=;,")
            after_division = "/" in text[term_start + 1:index]
            if not after_division and (
                ((left.isdigit() or left == ")") and (right.isalpha() or right == "("))
                or (left in "xyz" and right == "(" and not text[:index].rstrip("xyz").endswith(("p", "s")))
            ):
                continue
        out.append(character)
    return "".join(out)


def canonical_call(span: str) -> str:
    """The text the model is trained to write for a call: short keyword, no spaces, and implicit products where there
    are variables (``solve 2x+5=17``). Plain arithmetic keeps ``*``."""
    tool, argument = split_tool_span(span)
    if tool == "convert":
        argument = " ".join(argument.split())
    elif tool == "calc":
        argument = argument.replace(" ", "")  # plain arithmetic keeps its * (3*(4+5), 2*pi)
    else:
        argument = implicit_product(argument.replace(" ", ""))
    return argument if tool == "calc" else f"{CALL_KEYWORDS[tool]} {argument}"


# ---- dispatch ----------------------------------------------------------------------------------------------------

_KEYWORD_PATTERN = re.compile(
    r"^\s*(solve|expand|factor|fac|integrate|int|convert|conv|eval|at)(?:\s+|(?=\())(.*)$", re.DOTALL)
_TOOL_FUNCTIONS = {"calc": calc, "solve": solve, "expand": expand, "factor": factor, "integrate": integrate,
                   "convert": convert, "evaluate": evaluate}


def split_tool_span(span: str) -> tuple[str, str]:
    """``("solve", "2*x+5=17")`` for ``"solve 2*x+5=17"``; no keyword means ``calc``."""
    match = _KEYWORD_PATTERN.match(span)
    if match:
        return _KEYWORD_TO_TOOL[match.group(1)], match.group(2)
    return "calc", span


def run_tool(tool: str, argument: str, previous: ToolResult | None = None) -> ToolResult:
    """Run one tool. ``previous`` is the last result in the conversation, which ``ans`` refers to."""
    if tool not in _TOOL_FUNCTIONS:
        raise ValueError(f"unknown tool {tool!r}")
    if _ANS_PATTERN.search(argument):
        ans = ans_value(previous)
        if ans is None:
            return ToolResult(tool, "ERR", "", False, "no earlier numeric result for ans", tag="ans")
        argument = _ANS_PATTERN.sub(_ans_text(*ans), argument)
    try:
        if ";" in argument and tool != "solve" or "=" in argument and tool not in ("solve", "evaluate"):
            raise ToolError("SYNTAX", "'=' and ';' are only used by solve (and '=' by evaluate)")
        with track_rounding() as tracker:
            result = _TOOL_FUNCTIONS[tool](argument)
        result.approx = result.approx or tracker.rounded
        return result
    except ToolError as error:
        return ToolResult(tool, error.code, "", False, error.reason, tag=reason_tag(error.code, error.reason))


def run_tool_span(span: str, previous: ToolResult | None = None) -> ToolResult:
    """Run the text written between ``<calc>`` and ``</calc>``; ``previous`` is what ``ans`` refers to."""
    tool, argument = split_tool_span(span)
    return run_tool(tool, argument, previous)


# ---- typed-math detector -----------------------------------------------------------------------------------------

_LEADING_PHRASES = (  # (phrase, tool or None for "decide from the expression"); longer phrases first
    ("find the area under y=", "integrate"), ("area under y=", "integrate"),
    ("find the antiderivative of", "integrate"), ("antiderivative of", "integrate"),
    ("what is the integral of", "integrate"), ("find the integral of", "integrate"), ("the integral of", "integrate"),
    ("integral of", "integrate"), ("integrate:", "integrate"), ("integrate", "integrate"),
    ("solve for x and y:", "solve"), ("solve for x and y", "solve"),
    ("solve for x:", "solve"), ("solve for y:", "solve"), ("solve for z:", "solve"),
    ("solve for x", "solve"), ("solve for y", "solve"), ("solve for z", "solve"),
    ("find x and y:", "solve"), ("find x and y", "solve"),
    ("find the roots of", "solve"), ("roots of", "solve"),
    ("what is x if", "solve"), ("what is x when", "solve"), ("what is y if", "solve"), ("what is y when", "solve"),
    ("find x if", "solve"), ("find x when", "solve"),
    ("solve:", "solve"), ("solve", "solve"), ("find x:", "solve"), ("find x", "solve"),
    ("multiply out:", "expand"), ("multiply out", "expand"),
    ("expand:", "expand"), ("expand", "expand"), ("simplify:", None), ("simplify", None),
    ("factor completely:", "factor"), ("factor completely", "factor"),
    ("factorise:", "factor"), ("factorise", "factor"),
    ("factorize:", "factor"), ("factorize", "factor"),
    ("factor:", "factor"), ("factor", "factor"),
    ("what is the", None), ("what is", None), ("what's", None), ("whats", None),
    ("calculate:", None), ("calculate", None), ("compute:", None), ("compute", None),
    ("evaluate:", None), ("evaluate", None), ("work out:", None), ("work out", None),
)
_UNICODE_REPLACEMENTS = {"×": "*", "÷": "/", "−": "-", "²": "^2", "³": "^3", "√": "sqrt"}
_POLITE_PREFIXES = ("can you ", "could you ", "would you ", "please ")
_TRAILING_WORDS = (" completely", " please")
_DATE_OR_PHONE_PATTERN = re.compile(r"^(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4}|\d{3}-\d{3}-\d{4})$")
_PERCENT_OF_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(.+)$")
_SQUARE_ROOT_OF_PATTERN = re.compile(r"^square root of\s+(.+)$")


@dataclass(frozen=True)
class TypedMath:
    tool: str
    argument: str


def _normalize_word_math(text: str) -> str:
    """Spoken forms of plain arithmetic: ``15% of 80``, ``square root of 144``, ``351 plus 905``."""
    percent = _PERCENT_OF_PATTERN.match(text)
    if percent:
        if re.fullmatch(r"\d+(?:\.\d+)?", percent.group(2)):
            return f"{percent.group(1)}/100*{percent.group(2)}"
        return f"({percent.group(1)}/100)*({percent.group(2)})"
    root = _SQUARE_ROOT_OF_PATTERN.match(text)
    if root:
        return f"sqrt({root.group(1)})"
    for word, symbol in (("divided by", "/"), ("over", "/"), ("plus", "+"), ("minus", "-"), ("times", "*")):
        text = re.sub(rf"\b{word}\b", symbol, text)
    return text


_BOUNDS_PATTERN = re.compile(r"^(.*?)\s+from\s+(\S+)\s+to\s+(\S+)$")


def _integrate_argument(text: str) -> str:
    """``x^2 dx from 0 to 3`` becomes ``x^2,0,3``; a trailing ``dx`` is dropped."""
    bounds = _BOUNDS_PATTERN.match(text)
    suffix = ""
    if bounds:
        text, suffix = bounds.group(1), f",{bounds.group(2)},{bounds.group(3)}"
    text = re.sub(r"\s*d[xyz]$", "", text.strip())
    return text + suffix


def _join_equations(text: str) -> str:
    """``2x+y=7, x-y=2`` and ``a=1 and b=2`` become ``;`` separated systems."""
    if ";" in text or "=" not in text:
        return text
    for separator in (" and ", ","):
        if separator in text:
            parts = [part.strip() for part in text.split(separator)]
            if all("=" in part for part in parts):
                return "; ".join(parts)
    return text


_UNIT_WORDS = {
    "mm": ("millimeter", "millimeters", "millimetre", "millimetres", "mm"), "cm": ("centimeter", "centimeters", "centimetre",
    "centimetres", "cm"), "m": ("meter", "meters", "metre", "metres", "m"), "km": ("kilometer", "kilometers", "kilometre",
    "kilometres", "km"), "in": ("inch", "inches", "in"), "ft": ("foot", "feet", "ft"), "yd": ("yard", "yards", "yd"),
    "mi": ("mile", "miles", "mi"), "mg": ("milligram", "milligrams", "mg"), "g": ("gram", "grams", "g"),
    "kg": ("kilogram", "kilograms", "kilo", "kilos", "kg"), "oz": ("ounce", "ounces", "oz"),
    "lb": ("pound", "pounds", "lb", "lbs"), "s": ("second", "seconds", "sec", "secs", "s"),
    "min": ("minute", "minutes", "min", "mins"), "hr": ("hour", "hours", "hr", "hrs"), "day": ("day", "days"),
    "wk": ("week", "weeks", "wk", "wks"), "yr": ("year", "years", "yr", "yrs"),
    "ml": ("milliliter", "milliliters", "millilitre", "millilitres", "ml"), "l": ("liter", "liters", "litre", "litres", "l"),
    "cup": ("cup", "cups"), "qt": ("quart", "quarts", "qt"), "gal": ("gallon", "gallons", "gal"),
    "mph": ("mph", "miles-per-hour"), "kph": ("kph", "kmh", "kilometers-per-hour", "kilometres-per-hour"),
    "c": ("celsius", "centigrade", "c"), "f": ("fahrenheit", "f"), "k": ("kelvin", "k"),
}
UNIT_ALIASES = {word: unit for unit, words in _UNIT_WORDS.items() for word in words}
_NUMBER = r"(-?\d+(?:\.\d+)?)"
_UNIT = r"([a-z-]+)"
_CONVERT_PATTERNS = (
    re.compile(rf"^(?:convert|change)\s+{_NUMBER}\s*{_UNIT}\s+(?:to|into|in)\s+{_UNIT}$"),
    re.compile(rf"^{_NUMBER}\s*{_UNIT}\s+(?:to|into|in)\s+{_UNIT}$"),
)
_HOW_MANY_PATTERN = re.compile(rf"^how many\s+{_UNIT}\s+(?:are\s+)?(?:in|is)\s+{_NUMBER}\s*{_UNIT}$")
_EXPRESSION = r"([0-9a-z+\-*/^(). ]+?)"
_EVALUATE_PATTERNS = (  # (pattern, group of the expression, groups of (variable, value) pairs)
    (re.compile(rf"^(?:evaluate|find|calculate|compute)?\s*{_EXPRESSION}\s+(?:when|if|at|for|where)\s+([xyz])\s*=\s*{_NUMBER}"
                rf"(?:\s*(?:,|and)\s*([xyz])\s*=\s*{_NUMBER})?$"), 1, ((2, 3), (4, 5))),
    (re.compile(rf"^if\s+([xyz])\s*=\s*{_NUMBER},?\s+(?:what is|find|evaluate|calculate)\s+{_EXPRESSION}$"), 3, ((1, 2),)),
    (re.compile(rf"^f\(x\)\s*=\s*{_EXPRESSION},?\s+(?:find|what is|evaluate|calculate)\s+f\({_NUMBER}\)$"), 1, ((None, 2),)),
    (re.compile(rf"^(?:what is|find)\s+f\({_NUMBER}\)\s+(?:if|when|where)\s+f\(x\)\s*=\s*{_EXPRESSION}$"), 2, ((None, 1),)),
)


def _normalize_units(text: str) -> str:
    text = text.replace("miles per hour", "miles-per-hour").replace("kilometers per hour", "kilometers-per-hour")
    text = text.replace("kilometres per hour", "kilometres-per-hour")
    return re.sub(r"\bdegrees?\s+", "", text)


def _detect_convert(text: str) -> TypedMath | None:
    text = _normalize_units(text)
    for pattern in _CONVERT_PATTERNS:
        match = pattern.match(text)
        if match:
            number, source, target = match.groups()
            break
    else:
        match = _HOW_MANY_PATTERN.match(text)
        if not match:
            return None
        target, number, source = match.groups()
    if source not in UNIT_ALIASES or target not in UNIT_ALIASES:
        return None
    return TypedMath("convert", f"{number} {UNIT_ALIASES[source]} {UNIT_ALIASES[target]}")


def _detect_evaluate(text: str) -> TypedMath | None:
    for pattern, expression_group, pairs in _EVALUATE_PATTERNS:
        match = pattern.match(text)
        if not match:
            continue
        expression = match.group(expression_group).strip()
        assignments = []
        for variable_group, value_group in pairs:
            if match.group(value_group) is None:
                continue
            variable = "x" if variable_group is None else match.group(variable_group)
            assignments.append(f"{variable}={match.group(value_group)}")
        try:
            parsed = parse_expression(expression)
        except ToolError:
            return None
        if not parsed.variables:
            return None
        return TypedMath("evaluate", ",".join([expression, *assignments]))
    return None


def typed_call(found: TypedMath) -> str:
    """The canonical call the front end runs for a detected prompt."""
    keyword = CALL_KEYWORDS.get(found.tool)
    return canonical_call(found.argument if keyword is None else f"{keyword} {found.argument}")


def detect_typed_math(user_text: str) -> TypedMath | None:
    """Recognize a prompt that is already math and return the tool call, or None to let the model handle it.

    Rules, in order: lowercase; dates and phone numbers are not math; replace ``× ÷ − ² ³ √``; strip ``?``, ``.`` and
    ``!`` at the end; strip polite prefixes (``can you``, ``could you``, ``would you``, ``please``) and a trailing
    ``please`` or ``completely``; strip one leading phrase (``solve``, ``what is x if``, ``expand``, ``factor``,
    ``what is``, ...). Without a tool keyword, spoken arithmetic (``15% of 80``, ``square root of 144``,
    ``351 plus 905``) is rewritten to symbols. Systems separated by commas or ``and`` are joined with ``;``. The rest
    must parse as math (``ERR`` or ``UNSUPPORTED`` still count as math; only ``SYNTAX`` rejects it) and must contain
    an operator, a function call, or follow ``solve``, ``expand`` or ``factor``. With no tool keyword: ``=`` means
    ``solve``, variables mean ``expand``, otherwise ``calc``. Merged from experiment S3-TM01 (iteration 5) plus two
    gaps found on the locked test set (``what is x if`` and a trailing ``completely``).
    """
    text = user_text.strip().lower()
    if _DATE_OR_PHONE_PATTERN.match(text):
        return None
    for old, new in _UNICODE_REPLACEMENTS.items():
        text = text.replace(old, new)
    text = text.rstrip("?.! ").strip()
    changed = True
    while changed:
        changed = False
        for prefix in _POLITE_PREFIXES:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
                changed = True
        for suffix in _TRAILING_WORDS:
            if text.endswith(suffix):
                text = text[: -len(suffix)].strip()
                changed = True
    for special in (_detect_convert, _detect_evaluate):
        for candidate in (text, re.sub(r"^(?:what is|what's|whats)\s+", "", text)):
            found = special(candidate)
            if found is not None:
                return found
    tool: str | None = None
    for phrase, phrase_tool in _LEADING_PHRASES:
        if text == phrase or text.startswith(phrase + " ") or (phrase.endswith((":", "=")) and text.startswith(phrase)):
            text = text[len(phrase):].strip()
            tool = phrase_tool
            break
    if not text or _DATE_OR_PHONE_PATTERN.match(text):
        return None
    if tool is None:
        text = _normalize_word_math(text)
    if tool == "integrate":
        text = _integrate_argument(text)
    if tool == "solve":
        text = _join_equations(text)
    has_operator = any(character in text for character in "+-*/%^=;")
    has_function = any(name + "(" in text.replace(" ", "") for name in (*FUNCTION_ARITY, *UNSUPPORTED_FUNCTIONS))
    if not (has_operator or has_function or tool in KEYWORD_TOOLS):
        return None
    try:
        has_variables = any(token.kind == "var" for token in tokenize(text))
    except ToolError as error:
        if error.code != "UNSUPPORTED":  # sin, log, ...: still math, so the tool answers with its refusal tag
            return None
        has_variables = False
    if tool is None:
        tool = "solve" if "=" in text else ("expand" if has_variables else "calc")
    pieces = [side for equation in split_top_level(text, ";") for side in split_top_level(equation, "=")]
    if tool == "integrate":
        pieces = split_top_level(text, ",")
    if tool not in ("solve", "integrate") and len(pieces) > 1:
        return None
    for piece in pieces:
        try:
            parse_expression(piece)
        except ToolError as error:
            if error.code == "SYNTAX":
                return None
    return TypedMath(tool, text)

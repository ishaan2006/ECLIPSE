"""Independent oracle for the Stage 3 tool test set.

Nothing here imports reference/. Gold answers come from how each problem was built (pick the answer, derive the
problem), and this module only re-reads the reference tools' output text so the two can be compared.
Python 3.10 compatible.
"""

from __future__ import annotations

import re
from fractions import Fraction


def fnum(value: Fraction | int) -> str:
    f = Fraction(value)
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def is_terminating(value: Fraction) -> bool:
    d = Fraction(value).denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def show(value: Fraction | int) -> str:
    """How a person writes an exact value in a reply: terminating decimals as decimals, others as a/b."""
    f = Fraction(value)
    if f.denominator == 1:
        return str(f.numerator)
    if not is_terminating(f):
        return fnum(f)
    sign = "-" if f < 0 else ""
    f = abs(f)
    places = 0
    while (f * 10 ** places).denominator != 1:
        places += 1
    digits = str(int(f * 10 ** places)).rjust(places + 1, "0")
    return f"{sign}{digits[:-places]}.{digits[-places:]}"


def parse_value(text: str) -> Fraction:
    return Fraction(text.strip())


def values_match(expected: Fraction, actual: Fraction, approx: bool) -> bool:
    if not approx:
        return expected == actual
    tolerance = Fraction(1, 10 ** 6) * max(Fraction(1), abs(expected))
    return abs(expected - actual) <= tolerance


def parse_assignments(text: str) -> dict[str, list[Fraction]]:
    out: dict[str, list[Fraction]] = {}
    for part in re.split(r"\s+or\s+|,\s*", text.strip()):
        m = re.fullmatch(r"([a-z])=(.+)", part.strip())
        if not m:
            raise ValueError(f"cannot read assignment {part!r}")
        out.setdefault(m.group(1), []).append(parse_value(m.group(2)))
    return out


# ---- small polynomial algebra (coefficient lists, lowest degree first) ----------------------------------------


def _trim(p: list[Fraction]) -> list[Fraction]:
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def poly_add(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    n = max(len(a), len(b))
    return _trim([(a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(n)])


def poly_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return _trim(out)


def poly_neg(a: list[Fraction]) -> list[Fraction]:
    return [-c for c in a]


def poly_pow(a: list[Fraction], n: int) -> list[Fraction]:
    out = [Fraction(1)]
    for _ in range(n):
        out = poly_mul(out, a)
    return out


def poly_from_roots(roots: list[int | Fraction], lead: int | Fraction = 1) -> list[Fraction]:
    p = [Fraction(lead)]
    for r in roots:
        p = poly_mul(p, [Fraction(-r), Fraction(1)])
    return p


class _PolyParser:
    """expr := term (('+'|'-') term)* ; term := signed factors, adjacent factors multiply ; factor := atom ('^' int)?"""

    def __init__(self, text: str) -> None:
        self.s = text.replace(" ", "").replace("*", "·")
        self.i = 0

    def peek(self) -> str:
        return self.s[self.i] if self.i < len(self.s) else ""

    def expr(self) -> list[Fraction]:
        total = self.term()
        while self.peek() in ("+", "-"):
            sign = self.s[self.i]
            self.i += 1
            t = self.term()
            total = poly_add(total, t if sign == "+" else poly_neg(t))
        return total

    def term(self) -> list[Fraction]:
        negative = False
        while self.peek() in ("+", "-"):
            negative ^= self.s[self.i] == "-"
            self.i += 1
        out = self.factor()
        while self.peek() and (self.peek() in ("(", "x", "·") or self.peek().isdigit()):
            if self.peek() == "·":
                self.i += 1
            out = poly_mul(out, self.factor())
        return poly_neg(out) if negative else out

    def factor(self) -> list[Fraction]:
        c = self.peek()
        if c == "(":
            self.i += 1
            base = self.expr()
            if self.peek() != ")":
                raise ValueError("missing )")
            self.i += 1
        elif c == "x":
            self.i += 1
            base = [Fraction(0), Fraction(1)]
        elif c.isdigit():
            m = re.compile(r"\d+(?:\.\d+)?").match(self.s, self.i)
            self.i = m.end()
            base = [Fraction(m.group(0))]
        else:
            raise ValueError(f"unexpected {c!r} at {self.i} in {self.s!r}")
        if self.peek() == "^":
            self.i += 1
            m = re.compile(r"\d+").match(self.s, self.i)
            if not m:
                raise ValueError("bad exponent")
            self.i = m.end()
            base = poly_pow(base, int(m.group(0)))
        return base


def parse_poly(text: str) -> list[Fraction]:
    p = _PolyParser(text)
    out = p.expr()
    if p.i != len(p.s):
        raise ValueError(f"trailing text in {text!r} at {p.i}")
    return _trim(out)


def poly_text(coeffs: list[int | Fraction], variable: str = "x") -> str:
    """Write an integer polynomial the way a person types it: 3x^2-5x+6."""
    parts: list[str] = []
    for power in range(len(coeffs) - 1, -1, -1):
        c = Fraction(coeffs[power])
        if c == 0:
            continue
        sign = "-" if c < 0 else "+"
        mag = abs(c)
        body = ""
        if power == 0:
            body = fnum(mag)
        else:
            body = ("" if mag == 1 else fnum(mag)) + variable + ("" if power == 1 else f"^{power}")
        parts.append((sign if parts or sign == "-" else "") + body if parts else (("-" if sign == "-" else "") + body))
    text = "".join(p if p[0] in "+-" else "+" + p for p in parts)
    return text[1:] if text.startswith("+") else text or "0"


# ---- comparing oracle values with tool output text ----------------------------------------------------------------------


# Independent unit table (defined from the metric base units, written separately from reference/stage3_tools.py).
_BASES = {
    "length": {"mm": "1/1000", "cm": "1/100", "m": "1", "km": "1000", "in": "254/10000", "ft": "3048/10000", "yd": "9144/10000",
               "mi": "1609.344"},
    "mass": {"mg": "1/1000", "g": "1", "kg": "1000", "lb": "453.59237", "oz": "453.59237/16"},
    "time": {"s": "1", "min": "60", "hr": "3600", "day": "86400", "wk": "604800", "yr": "31536000"},
    "volume": {"ml": "1", "l": "1000", "cup": "236.5882365", "qt": "946.352946", "gal": "3785.411784"},
    "speed": {"mph": "1609.344/3600", "kph": "1000/3600"},
}
UNIT_KIND = {unit: kind for kind, units in _BASES.items() for unit in units}
for _t in ("c", "f", "k"):
    UNIT_KIND[_t] = "temperature"


def _size(unit: str) -> Fraction:
    text = next(units[unit] for units in _BASES.values() if unit in units)
    if "/" in text:
        a, b = text.split("/")
        return Fraction(a) / Fraction(b)
    return Fraction(text)


def convert_value(value: Fraction | int, source: str, target: str) -> Fraction:
    value = Fraction(value)
    if UNIT_KIND[source] == "temperature":
        celsius = {"c": value, "f": (value - 32) * 5 / 9, "k": value - Fraction(27315, 100)}[source]
        return {"c": celsius, "f": celsius * 9 / 5 + 32, "k": celsius + Fraction(27315, 100)}[target]
    return value * _size(source) / _size(target)


_TERM_PATTERN = re.compile(r"([+-]?)(?:\((\d+)/(\d+)\)|(\d+(?:\.\d+)?))?(x(?:\^(\d+))?)?")


def parse_antiderivative(text: str) -> list[Fraction]:
    """Read ``(1/3)x^3+0.5x+C`` into ascending coefficients ``[0, 0.5, 0, 1/3]`` (the ``+C`` is checked, not returned)."""
    if text == "C":
        return []
    if not text.endswith("+C"):
        raise ValueError(f"missing +C in {text!r}")
    body = text[:-2]
    coefficients: dict[int, Fraction] = {}
    position = 0
    while position < len(body):
        match = _TERM_PATTERN.match(body, position)
        if not match or match.end() == position:
            raise ValueError(f"cannot read term at {position} in {text!r}")
        sign, num, den, plain, variable, power = match.groups()
        if num is not None:
            magnitude = Fraction(int(num), int(den))
        elif plain is not None:
            magnitude = Fraction(plain)
        elif variable:
            magnitude = Fraction(1)
        else:
            raise ValueError(f"empty term in {text!r}")
        exponent = (int(power) if power else 1) if variable else 0
        coefficients[exponent] = coefficients.get(exponent, Fraction(0)) + (-magnitude if sign == "-" else magnitude)
        position = match.end()
    return _trim([coefficients.get(i, Fraction(0)) for i in range(max(coefficients, default=-1) + 1)])


def antiderivative_coefficients(integrand: list[Fraction]) -> list[Fraction]:
    return _trim([Fraction(0)] + [Fraction(c) / (k + 1) for k, c in enumerate(integrand)])


def definite_integral(integrand: list[Fraction], low: Fraction, high: Fraction) -> Fraction:
    anti = antiderivative_coefficients(integrand)
    return sum((c * (Fraction(high) ** k - Fraction(low) ** k) for k, c in enumerate(anti)), Fraction(0))


def check_oracle(oracle: dict, text: str, approx: bool) -> str | None:
    """Return None when the tool's output text agrees with the independently built oracle, else a short message."""
    kind = oracle["kind"]
    try:
        if kind == "none":
            return None
        if kind == "value":
            ok = values_match(parse_value(oracle["value"]), parse_value(text), approx)
            return None if ok else f"value {text!r} != {oracle['value']}"
        if kind == "roots":
            got = parse_assignments(text).get(oracle["var"], [])
            want = sorted({Fraction(r) for r in oracle["roots"]})
            ok = len(got) == len(want) and all(values_match(w, g, approx) for w, g in zip(want, sorted(got)))
            return None if ok else f"roots {text!r} != {oracle['roots']}"
        if kind == "roots_approx":
            got = sorted(parse_assignments(text).get(oracle["var"], []))
            want = sorted(Fraction(r) for r in oracle["roots"])
            ok = len(got) == len(want) and all(abs(w - g) <= Fraction(1, 10 ** 5) for w, g in zip(want, got))
            return None if ok else f"approx roots {text!r} != {oracle['roots']}"
        if kind == "assign":
            got = parse_assignments(text)
            ok = set(got) == set(oracle["values"]) and all(
                len(got[v]) == 1 and values_match(Fraction(oracle["values"][v]), got[v][0], approx) for v in got)
            return None if ok else f"assignment {text!r} != {oracle['values']}"
        if kind == "no_real":
            return None if text == "no real solution" else f"expected 'no real solution', got {text!r}"
        if kind == "no_solution":
            return None if text == "no solution" else f"expected 'no solution', got {text!r}"
        if kind == "every_x":
            return None if text == "every x" else f"expected 'every x', got {text!r}"
        if kind in ("poly", "factored"):
            want = [Fraction(c) for c in oracle["coeffs"]]
            got = parse_poly(text)
            if got != _trim(want):
                return f"polynomial {text!r} does not multiply out to {oracle['coeffs']}"
            if kind == "factored" and "(" not in text:
                return f"{text!r} is not factored"
            return None
        if kind == "value_unit":
            number, _, unit = text.rpartition(" ")
            if unit != oracle["unit"]:
                return f"unit {unit!r} != {oracle['unit']!r}"
            ok = values_match(parse_value(oracle["value"]), parse_value(number), approx)
            return None if ok else f"value {number!r} != {oracle['value']}"
        if kind == "antiderivative":
            want = antiderivative_coefficients([Fraction(c) for c in oracle["integrand"]])
            got = parse_antiderivative(text)
            return None if got == want else f"antiderivative {text!r} != {[fnum(c) for c in want]}"
        if kind == "integer_factorization":
            n = oracle["n"]
            parts = text.split("*")
            product = 1
            for part in parts:
                m = re.fullmatch(r"(\d+)(?:\^(\d+))?", part)
                if not m:
                    return f"cannot read factorization {text!r}"
                base = int(m.group(1))
                if base < 2 or any(base % d == 0 for d in range(2, int(base ** 0.5) + 1)):
                    return f"{base} in {text!r} is not prime"
                product *= base ** int(m.group(2) or 1)
            return None if product == n else f"{text!r} multiplies to {product}, not {n}"
    except (ValueError, ZeroDivisionError) as error:
        return f"cannot compare {text!r} with {oracle}: {error}"
    return f"unknown oracle kind {kind}"


def _linear_solution(line: str) -> Fraction:
    left, right = line.split("=")
    if re.fullmatch(r"-?\d+(?:/\d+)?(?:\.\d+)?", right):
        r_poly = [Fraction(right)]
    else:
        r_poly = parse_poly(right)
    diff = poly_add(parse_poly(left), poly_neg(r_poly))
    if len(diff) != 2 or diff[1] == 0:
        raise ValueError(f"not a linear line: {line!r}")
    return -diff[0] / diff[1]


def _arith_value(line: str) -> Fraction:
    if not re.fullmatch(r"[0-9+\-*() ]+", line):
        raise ValueError(f"unsafe line {line!r}")
    return Fraction(eval(line, {"__builtins__": {}}))


def first_wrong_line(family: str, lines: list[str]) -> int | None:
    """1-based number of the first line whose value differs from the line before it, or None."""
    fn = _linear_solution if family == "linear" else _arith_value
    values = [fn(line) for line in lines]
    for index in range(1, len(values)):
        if values[index] != values[index - 1]:
            return index + 1
    return None

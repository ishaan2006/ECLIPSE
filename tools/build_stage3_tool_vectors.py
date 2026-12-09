"""Write golden vectors for the Stage 3 v1 tools: ``golden/stage3_tools/vectors.json``.

The C port must reproduce every case exactly: same code, same injected text, same approx flag. Cases are a fixed
hand-checked list plus seeded random cases. Random cases carry an independent expectation (computed here with
plain ``Fraction`` arithmetic or from the roots they were built from) that ``tests/test_stage3_tools.py`` checks.

Run from the repository root: ``python -m tools.build_stage3_tool_vectors``.
"""
from __future__ import annotations

import json
import random
import re
from fractions import Fraction
from pathlib import Path

from reference.stage3_tools import run_tool_span

SEED = 20261117
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "golden/stage3_tools/vectors.json"

HAND_CASES = (
    # calc
    "3/4+1/6", "2^10", "2^-2", "-2^2", "(-2)^2", "2^3^2", "sqrt(16)", "sqrt(2)", "sqrt(1/4)", "sqrt(1000)",
    "sqrt(-1)", "7/2", "1/3", "22/7", "10%3", "-7%3", "7%-3", "gcd(12,18)", "lcm(4,6)", "gcd(0,0)",
    "round(2.345,2)", "round(-2.5)", "round(2.5)", "0.15*80", "1/0", "0^0", "0^-1", "99999999*99",
    "1234567890", "1.1234567", "2^0.5", "x+1", "pi*3^2", "2(3+4)", "abs(-3.5)", "1/2x", "3 4", "",
    "96/12", "351+905", "(1+2)*(3+4)", "-(-3)", "--3", "2^65", "1^64", "100000^2", "50000^2",
    "70/1.75^2", "2/3.0", "1000*1.05^14", "1000*1.05^15", "1000*(1+0.05/12)^60", "1.05^64", "sqrt(2)*sqrt(2)",
    "0.1^20", "2^31", "99999.999999*99999", "1234567.123456", "1000/7", "2/3",
    # expand
    "expand (x+2)*(x-3)", "expand (x+1)^2", "expand (2x-1)(x+3)", "expand (x+y)^2", "expand (x+1)^5",
    "expand x/2+x/3", "expand 3", "expand 1/x", "expand (x-1)(x+1)", "expand x-x", "expand (x+y+z)^2",
    "expand 2x(3x-4)", "expand (x^2+1)(x^2-1)", "expand pi*x", "expand sqrt(2)*x", "expand x/3+0.5",
    # factor
    "factor x^2-5x+6", "factor 2x^2+5x-3", "factor x^2-9", "factor x^2+1", "factor x^4+5x^2+4",
    "factor x^3-x", "factor x^2-6x+9", "factor 2x^2-8", "factor -x^2+1", "factor x^2/2-1/2", "factor 12",
    "factor 7", "factor -12", "factor 1", "factor 0", "factor 1/2", "factor x*y", "factor x^4-1",
    "factor 4x^2-4x+1", "factor x^3-2", "factor x", "factor 3x", "factor x^4-4", "factor x^4+4",
    "factor 6x^2+x-2", "factor x^3+1", "factor sqrt(2)x",
    # integrate
    "integrate x^3", "integrate 3x^2+2x+5", "integrate x^2,0,3", "integrate 2x,1,4", "integrate 0.5x,0,3", "integrate 5",
    "integrate 0", "integrate x^4-x,0,2", "integrate x^2,3,0", "integrate x^2,1,1", "integrate 1/2x^2", "integrate y^2",
    "integrate x*y", "integrate x^5", "integrate sqrt(x)", "integrate x^2,1", "integrate x^2,0,x", "integrate x^2,0,1,2",
    "integrate 1/x", "integrate x^2,0.5,2.5",
    # short keywords, implicit products, refusal tags
    "fac x^2-5x+6", "int 3x^2+2x,1,4", "solve 2x+5=17", "solve x(x+3)=40", "expand (x+2)(x-3)", "expand 2xy+x", "2(3+4)", "2pi",
    "sin(30)", "cos(0)", "ln(2)", "log(100)", "solve sin(x)=1", "solve 2^x=32", "solve 1/x=2", "solve x*y=6;x+y=5",
    "solve x^5=2", "1/0", "sqrt(-4)", "1000000*1000000", "gcd(1.5,3)", "round(1.5,9)", "3 4", "x+1",
    # convert
    "conv 96 in ft", "conv 5 ft in", "conv 100 f c", "conv 0 c f", "conv 300 k c", "conv 1 mi km", "conv 2 lb oz", "conv 1 gal qt",
    "conv 60 mph kph", "conv 3.5 hr min", "conv 1 yr day", "conv 5 kg ft", "conv 5 xx ft", "conv 5 in", "conv x in ft", "conv 1/3 ft in",
    "conv 250 cm m", "conv 0.5 l ml", "conv 1000000000 mm km", "conv -40 f c",
    # evaluate
    "at x^2+1,x=3", "at 2x+3y,x=1,y=2", "at x^2+y,x=2", "at x/3,x=1", "at x^2,x=0.5", "at x,x=y", "at 5,x=1", "at x^2+1", "at x^2+1,x=-2",
    "at (x+1)(x-1),x=1/2", "at x^3,x=1000", "at 2x,x=3,x=4",
    # solve
    "solve 2*x+5=17", "solve x*(x+3)=40", "solve x^2-5x+6=0", "solve x^2=2", "solve x^2+1=0",
    "solve x+y=30;x-y=4", "solve x+y=1;x+y=2", "solve x+y=1;2x+2y=2", "solve x+y+z=6;2x-y+z=3;x+2y-z=2",
    "solve x=x", "solve x+1=x", "solve x^3-6x^2+11x-6=0", "solve x^3-2=0", "solve x^4-5x^2+4=0",
    "solve x^4-4=0", "solve 2x+3y=6", "solve x^2+y=1;x+y=1", "solve 1/x=2", "solve x/0=1", "solve x=6",
    "solve 2+2=4", "solve 2+2=5", "solve x^2-5x+3=0", "solve x^2-4", "solve x^2=2;y=1", "solve x=1=2",
    "solve x+y=1;x-y", "solve 3x/4=6", "solve 0.5*x+1.25=3", "solve (x-1)^2=0", "solve x^4+4=0",
    "solve x^2-2x-1=0", "solve 1000x^2-1=0", "solve x+y=3;x-y=1;2x+y=5", "solve a+b=3;a-b=1",
    "solve 2*x=pi", "solve 1.5x=1", "solve x+y=1.5;x-y=0.2", "solve x^2=2.25",
    # not a tool span
    "3=4", "expand x=1", "calculate 3+4",
)


def _random_operand(rng: random.Random) -> tuple[str, Fraction]:
    if rng.random() < 0.15:
        whole, places = rng.randint(0, 99), rng.randint(1, 3)
        digits = rng.randint(0, 10 ** places - 1)
        text = f"{whole}.{digits:0{places}d}"
        return text, Fraction(whole * 10 ** places + digits, 10 ** places)
    value = rng.randint(1, 999)
    return str(value), Fraction(value)


def _random_calc(rng: random.Random) -> tuple[str, Fraction | None]:
    """A random expression and its value from Python's own Fraction arithmetic (None if it divides by zero).

    The expected value is computed by Python's evaluator, not by the tool parser, so it is an independent check of
    precedence and exact arithmetic.
    """
    text, _ = _random_operand(rng)
    for _ in range(rng.randint(1, 3)):
        right_text, _ = _random_operand(rng)
        if rng.random() < 0.3:
            other_text, _ = _random_operand(rng)
            right_text = f"({right_text}+{other_text})"
        text += rng.choice("+-*/") + right_text
    python_expression = re.sub(r"\d+(?:\.\d+)?", lambda m: f'Fraction("{m.group()}")', text)
    try:
        value = eval(python_expression, {"__builtins__": {}}, {"Fraction": Fraction})
    except ZeroDivisionError:
        value = None
    return text, value


def _expand_roots(roots: list[Fraction], lead: int = 1) -> list[Fraction]:
    coefficients = [Fraction(lead)]
    for root in roots:  # multiply by (x - root)
        shifted = [Fraction(0)] + coefficients
        scaled = [coefficient * root for coefficient in coefficients] + [Fraction(0)]
        coefficients = [s - t for s, t in zip(shifted, scaled, strict=True)]
    return coefficients  # ascending


def _polynomial_text(coefficients: list[Fraction]) -> str:
    terms = []
    for exponent in range(len(coefficients) - 1, -1, -1):
        coefficient = coefficients[exponent]
        if coefficient == 0:
            continue
        number = f"({coefficient})" if coefficient.denominator != 1 else str(coefficient)
        if exponent == 0:
            terms.append(f"+{number}")
        else:
            power = "x" if exponent == 1 else f"x^{exponent}"
            terms.append(f"+{number}*{power}")
    return "".join(terms).lstrip("+") or "0"


def random_cases(rng: random.Random) -> list[dict]:
    cases: list[dict] = []
    for _ in range(120):
        text, value = _random_calc(rng)
        cases.append({"span": text, "expected_value": None if value is None else str(value)})
    for _ in range(60):
        roots = [Fraction(rng.randint(-9, 9), rng.choice((1, 1, 1, 2, 3))) for _ in range(rng.randint(1, 4))]
        lead = rng.choice((1, 1, 2, -1, 3))
        coefficients = _expand_roots(roots, lead)
        cases.append({"span": "factor " + _polynomial_text(coefficients), "expected_roots": sorted(map(str, roots))})
    for _ in range(80):
        roots = [Fraction(rng.randint(-12, 12), rng.choice((1, 1, 2, 3))) for _ in range(rng.randint(1, 4))]
        coefficients = _expand_roots(roots, rng.choice((1, 2, -1)))
        cases.append({"span": "solve " + _polynomial_text(coefficients) + "=0",
                      "expected_roots": sorted(map(str, set(roots)))})
    for _ in range(30):
        a, b, c = rng.randint(1, 9), rng.randint(-20, 20), rng.randint(-20, 20)
        cases.append({"span": f"solve {a}*x^2+{b}*x+{c}=0".replace("+-", "-"), "quadratic": [a, b, c]})
    for _ in range(40):
        size = rng.choice((2, 3))
        names = "xyz"[:size]
        solution = {name: rng.randint(-9, 9) for name in names}
        equations = []
        for _ in range(size):
            weights = {name: rng.randint(-5, 5) for name in names}
            left = "+".join(f"{w}*{name}" for name, w in weights.items()).replace("+-", "-")
            right = sum(w * solution[name] for name, w in weights.items())
            equations.append(f"{left}={right}")
        cases.append({"span": "solve " + ";".join(equations),
                      "expected_solution": {k: str(v) for k, v in solution.items()}})
    return cases


# (span after "ans" is available, the earlier span whose result ans refers to)
ANS_CASES = [
    ("ans/2", "365+101"), ("3ans+1", "solve 2x+5=17"), ("ans^2", "sqrt(2)"), ("ans*3", "1/3"), ("conv ans ft m", "20"),
    ("ans+1", "solve x^2=9"), ("ans+1", "expand (x+1)^2"), ("ans+1", "1/0"), ("ans+ans", "int x^2,0,3"), ("at x+ans,x=2", "7"),
    ("ans", "conv 96 in ft"), ("ans*2", "100/3"), ("ans/7", "0.1+0.2"), ("sqrt(ans)", "16"), ("ans-ans", "pi"),
]


def build_vectors() -> dict:
    rng = random.Random(SEED)
    cases = [{"span": span} for span in HAND_CASES] + random_cases(rng)
    for case in cases:
        result = run_tool_span(case["span"])
        case.update(tool=result.tool, code=result.code, injected_text=result.injected_text, approx=result.approx)
    for span, earlier in ANS_CASES:
        previous = run_tool_span(earlier)
        result = run_tool_span(span, previous)
        cases.append({"span": span, "previous_span": earlier, "tool": result.tool, "code": result.code,
                      "injected_text": result.injected_text, "approx": result.approx})
    return {
        "description": "Stage 3 v1 tool vectors: span between <calc> and </calc> -> code, injected text, approx",
        "contract": "docs/stage3_tools_v1.md",
        "seed": SEED,
        "case_count": len(cases),
        "cases": cases,
    }


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(build_vectors(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

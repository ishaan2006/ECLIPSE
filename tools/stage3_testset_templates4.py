"""Templates for the locked Stage 3 tool test set (test_v3). Part 4: integrals (added to scope 2026-11-17, after
test_v2). Polynomial integrands only; everything else is a near miss that must still be refused."""

from __future__ import annotations

from fractions import Fraction

from tools.stage3_testset_oracle import definite_integral, fnum, poly_text
from tools.stage3_testset_templates import REGISTRY, register  # noqa: F401
from tools.stage3_testset_templates2 import _star


def _integrand(rng, max_degree: int = 3):
    degree = rng.randint(1, max_degree)
    coefficients = [rng.randint(-5, 6) for _ in range(degree)] + [rng.randint(1, 6)]
    return coefficients  # ascending


def _indefinite(prompt_fmt: str, rng) -> dict:
    coefficients = _integrand(rng)
    shown = poly_text(coefficients)
    return {"prompt": prompt_fmt.format(p=shown), "kind": "typed", "path": "front_end", "call": f"integrate {_star(shown)}",
            "tail": ".", "oracle": {"kind": "antiderivative", "integrand": [fnum(c) for c in coefficients]}, "final_values": []}


def _definite(prompt_fmt: str, rng, max_degree: int = 3) -> dict:
    coefficients = _integrand(rng, max_degree)
    low = rng.randint(-3, 3)
    high = low + rng.randint(1, 5)
    shown = poly_text(coefficients)
    value = definite_integral([Fraction(c) for c in coefficients], Fraction(low), Fraction(high))
    return {"prompt": prompt_fmt.format(p=shown, a=low, b=high), "kind": "typed", "path": "front_end",
            "call": f"integrate {_star(shown)},{low},{high}", "tail": ".",
            "oracle": {"kind": "value", "value": fnum(value)}, "final_values": []}


@register("TI01", "typed_integral", "indefinite", 4)
def ti01(rng):
    return _indefinite("integrate {p}", rng)


@register("TI02", "typed_integral", "integral_of", 4)
def ti02(rng):
    return _indefinite("what is the integral of {p}", rng)


@register("TI03", "typed_integral", "definite", 4)
def ti03(rng):
    return _definite("integrate {p} from {a} to {b}", rng)


@register("TI04", "typed_integral", "area_under", 3)
def ti04(rng):
    case = _definite("find the area under y={p} from {a} to {b}", rng, max_degree=1)
    return case


@register("TI05H", "typed_integral", "antiderivative_polite", 3, True)
def ti05h(rng):
    return _indefinite("can you find the antiderivative of {p}", rng)


@register("TI06H", "typed_integral", "definite_polite", 3, True)
def ti06h(rng):
    return _definite("can you integrate {p} from {a} to {b}", rng)

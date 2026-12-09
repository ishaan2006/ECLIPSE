"""Templates for the locked Stage 3 tool test set (test_v1). Part 2: typed math, out of scope, missing input,
chat, follow-ups and check-my-work."""

from __future__ import annotations

from fractions import Fraction

from tools.stage3_testset_oracle import fnum, poly_from_roots, poly_mul, poly_text
from tools.stage3_testset_templates import register, value_case

# ---- typed calc -----------------------------------------------------------------------------------------------------


def _typed_value(prompt: str, call: str, value: Fraction | int) -> dict:
    c = value_case(prompt, call, value, ".")
    c["kind"] = "typed"
    c["path"] = "front_end"
    return c


@register("TC01", "typed_calc", "words_plus", 3)
def tc01(rng):
    a, b = rng.randint(10, 999), rng.randint(10, 999)
    return _typed_value(f"{a} plus {b}", f"{a}+{b}", a + b)


@register("TC02", "typed_calc", "what_is", 3)
def tc02(rng):
    a, b = rng.randint(3, 99), rng.randint(3, 99)
    return _typed_value(f"what is {a}*{b}", f"{a}*{b}", a * b)


@register("TC03", "typed_calc", "fractions", 3)
def tc03(rng):
    p, q, r, s = rng.randint(1, 5), rng.randint(2, 9), rng.randint(1, 5), rng.randint(2, 9)
    return _typed_value(f"{p}/{q}+{r}/{s}", f"{p}/{q}+{r}/{s}", Fraction(p, q) + Fraction(r, s))


@register("TC04", "typed_calc", "parentheses", 3)
def tc04(rng):
    a, b, c = rng.randint(2, 40), rng.randint(2, 40), rng.randint(2, 20)
    return _typed_value(f"({a}+{b})*{c}", f"({a}+{b})*{c}", (a + b) * c)


@register("TC05", "typed_calc", "percent_of", 3)
def tc05(rng):
    p, n = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 60, 75]), rng.choice(range(20, 400, 20))
    return _typed_value(f"{p}% of {n}", f"{p}/100*{n}", Fraction(p * n, 100))


@register("TC06", "typed_calc", "square_root", 3)
def tc06(rng):
    a = rng.randint(3, 90)
    return _typed_value(f"square root of {a * a}", f"sqrt({a * a})", a)


@register("TC07", "typed_calc", "divided_by", 3)
def tc07(rng):
    a, b = rng.randint(2, 200), rng.randint(2, 24)
    return _typed_value(f"{a} divided by {b}", f"{a}/{b}", Fraction(a, b))


@register("TC08", "typed_calc", "power", 3)
def tc08(rng):
    a, k = rng.randint(2, 15), rng.randint(2, 4)
    return _typed_value(f"{a}^{k}", f"{a}^{k}", a ** k)


@register("TC09", "typed_calc", "words_minus", 3)
def tc09(rng):
    a, b = rng.randint(20, 999), rng.randint(5, 400)
    return _typed_value(f"what is {a} minus {b}", f"{a}-{b}", a - b)


@register("TC10H", "typed_calc", "unicode_times", 4, True)
def tc10h(rng):
    a, b = rng.randint(3, 99), rng.randint(3, 99)
    return _typed_value(f"work out {a} × {b}", f"{a}*{b}", a * b)


@register("TC11H", "typed_calc", "polite", 4, True)
def tc11h(rng):
    a, b = rng.randint(10, 999), rng.randint(10, 999)
    return _typed_value(f"can you work out {a} plus {b}", f"{a}+{b}", a + b)


@register("TC12H", "typed_calc", "calculate_square", 4, True)
def tc12h(rng):
    a, b = rng.randint(1, 15), rng.randint(1, 15)
    return _typed_value(f"calculate ({a}+{b})^2", f"({a}+{b})^2", (a + b) ** 2)


# ---- typed solve -------------------------------------------------------------------------------------------------------


def _lin_eq(rng):
    a, x, b = rng.randint(2, 12), rng.randint(-9, 20), rng.randint(-15, 30)
    c = a * x + b
    shown = f"{a}x{'+' if b >= 0 else '-'}{abs(b)}={c}" if b else f"{a}x={c}"
    call = shown.replace(f"{a}x", f"{a}*x")
    return shown, call, x


def _quad_eq(rng, lead_options=(1,)):
    r1, r2 = rng.randint(-9, 9), rng.randint(-9, 9)
    lead = rng.choice(lead_options)
    poly = poly_from_roots([r1, r2], lead)
    shown = poly_text(poly) + "=0"
    return shown, r1, r2


def _typed_solve(prompt: str, call: str, oracle: dict, final_text: str = "") -> dict:
    return {"prompt": prompt, "kind": "typed", "path": "front_end", "call": call, "tail": ".", "oracle": oracle,
            "final_values": []}


def _star(text: str) -> str:
    """Write implicit multiplication explicitly for the call the model would emit: 3x -> 3*x."""
    out = []
    for i, ch in enumerate(text):
        out.append(ch)
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if (ch.isdigit() or ch in ")") and nxt in ("x", "y", "(") or ch in "xy" and nxt == "(":
            out.append("*")
    return "".join(out)


def _lin_case(prompt_fmt: str, rng):
    shown, call, x = _lin_eq(rng)
    return _typed_solve(prompt_fmt.format(eq=shown), f"solve {call}", {"kind": "assign", "values": {"x": str(x)}})


def _quad_case(prompt_fmt: str, rng, lead_options=(1,)):
    shown, r1, r2 = _quad_eq(rng, lead_options)
    roots = sorted({r1, r2})
    return _typed_solve(prompt_fmt.format(eq=shown), f"solve {_star(shown)}",
                        {"kind": "roots", "var": "x", "roots": [str(r) for r in roots]})


@register("TS01", "typed_solve", "solve_linear", 4)
def ts01(rng):
    return _lin_case("solve {eq}", rng)


@register("TS02", "typed_solve", "solve_quadratic", 4)
def ts02(rng):
    return _quad_case("solve {eq}", rng, (1, 1, 2, 3))


@register("TS03", "typed_solve", "bare_quadratic", 4)
def ts03(rng):
    return _quad_case("{eq}", rng, (1, 1, 2))


@register("TS04", "typed_solve", "find_x", 3)
def ts04(rng):
    return _lin_case("find x: {eq}", rng)


def _system(rng):
    x, y = rng.randint(-8, 15), rng.randint(-8, 15)
    while True:
        a, b, c, d = (rng.randint(-4, 5) for _ in range(4))
        if a * d - b * c != 0 and 0 not in (a, b, c, d):
            break

    def eq(p, q, r):
        left = f"{p}x" if abs(p) != 1 else ("x" if p == 1 else "-x")
        left += f"{'+' if q > 0 else '-'}{'' if abs(q) == 1 else abs(q)}y"
        return f"{left}={r}"
    return eq(a, b, a * x + b * y), eq(c, d, c * x + d * y), x, y


@register("TS05", "typed_solve", "system_semicolon", 4)
def ts05(rng):
    e1, e2, x, y = _system(rng)
    return _typed_solve(f"solve {e1}; {e2}", f"solve {_star(e1)};{_star(e2)}",
                        {"kind": "assign", "values": {"x": str(x), "y": str(y)}})


@register("TS06", "typed_solve", "system_comma", 4)
def ts06(rng):
    e1, e2, x, y = _system(rng)
    return _typed_solve(f"solve {e1}, {e2}", f"solve {_star(e1)};{_star(e2)}",
                        {"kind": "assign", "values": {"x": str(x), "y": str(y)}})


@register("TS07H", "typed_solve", "polite_solve", 4, True)
def ts07h(rng):
    return _lin_case("can you solve {eq}", rng)


@register("TS08H", "typed_solve", "what_is_x_if", 4, True)
def ts08h(rng):
    return _lin_case("what is x if {eq}", rng)


@register("TS09", "typed_solve", "no_solution_cases", 3)
def ts09(rng):
    kind = rng.choice(["none", "every", "noreal"])
    a, b = rng.randint(2, 9), rng.randint(1, 20)
    if kind == "none":
        eq = f"{a}x+{b}={a}x+{b + rng.randint(1, 9)}"
        oracle = {"kind": "no_solution"}
    elif kind == "every":
        eq = f"{a}x+{b}={a}x+{b}"
        oracle = {"kind": "every_x"}
    else:
        eq = f"x^2+{b}=0"
        oracle = {"kind": "no_real"}
    return _typed_solve(f"solve {eq}", f"solve {_star(eq)}", oracle)


# ---- typed expand and factor -------------------------------------------------------------------------------------------


def _signed(n: int) -> str:
    return f"+{n}" if n >= 0 else f"-{-n}"


def _expand_case(prompt_fmt: str, rng, lead: int = 1, square: bool = False):
    a, b = rng.randint(-9, 9) or 1, rng.randint(-9, 9) or 2
    if square:
        factors = [[Fraction(a), Fraction(1)]] * 2
        shown = f"(x{_signed(a)})^2"
        call_text = shown
    else:
        factors = [[Fraction(a), Fraction(1)], [Fraction(b), Fraction(1)]]
        shown = f"(x{_signed(a)})(x{_signed(b)})"
        call_text = f"(x{_signed(a)})*(x{_signed(b)})"
    if lead != 1:
        shown, call_text = f"{lead}{shown}", f"{lead}*{call_text}"
    poly = [Fraction(lead)]
    for f in factors:
        poly = poly_mul(poly, f)
    return {"prompt": prompt_fmt.format(e=shown), "kind": "typed", "path": "front_end", "call": f"expand {call_text}",
            "tail": ".", "oracle": {"kind": "poly", "coeffs": [fnum(c) for c in poly]}, "final_values": []}


@register("TE01", "typed_expand", "expand_product", 4)
def te01(rng):
    return _expand_case("expand {e}", rng)


@register("TE02", "typed_expand", "bare_product", 4)
def te02(rng):
    return _expand_case("{e}", rng)


@register("TE03", "typed_expand", "multiply_out", 4)
def te03(rng):
    return _expand_case("multiply out {e}", rng)


@register("TE04", "typed_expand", "square", 4)
def te04(rng):
    return _expand_case("expand {e}", rng, square=True)


@register("TE05H", "typed_expand", "polite", 4, True)
def te05h(rng):
    return _expand_case("can you expand {e}", rng)


@register("TE06H", "typed_expand", "with_lead", 4, True)
def te06h(rng):
    return _expand_case("expand {e}", rng, lead=rng.choice([2, 3, 4, 5]))


def _factor_case(prompt_fmt: str, rng, lead_options=(1,), roots=None):
    r1, r2 = (rng.randint(-9, 9), rng.randint(-9, 9)) if roots is None else roots
    lead = rng.choice(lead_options)
    poly = poly_from_roots([r1, r2], lead)
    shown = poly_text(poly)
    return {"prompt": prompt_fmt.format(e=shown), "kind": "typed", "path": "front_end", "call": f"factor {_star(shown)}",
            "tail": ".", "oracle": {"kind": "factored", "coeffs": [fnum(c) for c in poly], "factor_count": 2},
            "final_values": []}


@register("TF01", "typed_factor", "factor_quadratic", 4)
def tf01(rng):
    return _factor_case("factor {e}", rng)


@register("TF02", "typed_factor", "factorise_lead", 4)
def tf02(rng):
    return _factor_case("factorise {e}", rng, (2, 3))


@register("TF03", "typed_factor", "completely", 3)
def tf03(rng):
    return _factor_case("factor {e} completely", rng)


@register("TF04", "typed_factor", "difference_of_squares", 4)
def tf04(rng):
    a = rng.randint(2, 15)
    return _factor_case("factor {e}", rng, roots=(a, -a))


@register("TF05H", "typed_factor", "polite", 4, True)
def tf05h(rng):
    return _factor_case("can you factor {e}", rng)


@register("TF06H", "typed_factor", "integer", 4, True)
def tf06h(rng):
    n = rng.choice([v for v in range(12, 1000) if v % 4 == 0 or v % 9 == 0 or v % 6 == 0])
    return {"prompt": f"factor {n}", "kind": "typed", "path": "front_end", "call": f"factor {n}", "tail": ".",
            "oracle": {"kind": "integer_factorization", "n": n}, "final_values": []}

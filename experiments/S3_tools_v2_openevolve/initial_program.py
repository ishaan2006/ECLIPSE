"""Stage 3 v2 Extended Math & Science Tools (Tiers 1, 2, and 3).

Covers all 14 formerly out-of-scope (`O01`–`O14`) mathematical capabilities on top of `reference/stage3_tools.py`:
  Tier 1:
    1. O01 Derivatives (`diff x^3+4x` -> `3x^2+4`)
    2. O08 High-degree polynomials (`expand (x+1)^7`, `int x^5`, `fac x^6-9`)
    3. O03 Linear inequalities (`solve 3x+5>20` -> `x>5`, flips sign on negative multiplier)
    4. O04 Absolute-value equations (`solve |x-5|=3`, `solve abs(x+2)=7`)
    5. O05 Rational equations with variable denominators (`solve x/(x-2)=4`, `solve 1/x+1/3=5`)
    6. O06 Radical equations (`solve sqrt(x+4)=3`, with extraneous-root filtering)
  Tier 2:
    7. O09 Irrational cubics & higher-degree real roots (`solve x^3-2x-5=0` -> `x=2.094551`)
    8. O14a 4+ variable linear systems (`solve a+b+c+d=10; a-b=2; c+d=4; a+c=7`)
    9. O12 Statistics (`mean 2,4,6,8`, `var ...`, `sd ...`, `linreg (1,2),(2,4),(3,6)`)
   10. O11 Complex numbers (`(2+3i)*(1-i)` -> `5+i`, `solve x^2+9=0` -> `x=-3i or x=3i`)
   11. O13 Matrices (`det [[1,2],[3,4]]`, `matmul [[1,2],[3,4]],[[5,6],[7,8]]`, `inv [[1,2],[3,4]]`)
  Tier 3:
   12. O14b Nonlinear 2x2 systems (`solve x*y=12;x+y=7`, `solve x^2+y^2=25;x+y=7`)
   13. O07 & O10 Trigonometry, exponentials & logarithms (`sin(30)`, `cos(60)`, `log(2,16)`, `solve 2^x=32`, `solve ln(x)=3`, `solve sin(x)=0.5`)
   14. O02 Elementary non-polynomial integrals (`int sin(3x)`, `int 1/x,1,4`, `int sqrt(4x)`, `int e^(2x)`)
"""
from __future__ import annotations

import math
import re
from fractions import Fraction

import reference.stage3_tool_math as tm
from reference.stage3_tool_math import (
    Polynomial,
    ToolError,
    check,
    display_is_rounded,
    format_number,
    format_polynomial,
    parse_expression,
    poly_add,
    poly_multiply,
    poly_subtract,
    split_top_level,
    univariate_coefficients,
)
from reference.stage3_tools import (
    ToolResult,
    _ok,
    _solve_univariate,
    primitive_part,
    rational_roots,
    run_tool_span,
)

# EVOLVE-BLOCK-START

V2_MAX_DEGREE = 12


def _fmt_frac(value: Fraction, approx: bool = False, decimal: bool = False) -> str:
    return format_number(check(value), approx or display_is_rounded(value, approx, decimal), decimal)


def _fmt_float6(value: float) -> tuple[str, Fraction]:
    if not math.isfinite(value):
        raise ToolError("ERR", "value out of range")
    scaled = round(value * 1_000_000)
    frac = check(Fraction(scaled, 1_000_000))
    return format_number(frac, True, True), frac


def _parse_high_degree(expr: str, max_deg: int = V2_MAX_DEGREE):
    saved = tm.MAXIMUM_DEGREE
    tm.MAXIMUM_DEGREE = max_deg
    try:
        return parse_expression(expr)
    finally:
        tm.MAXIMUM_DEGREE = saved


# ---- Tier 1.1: O01 Derivatives -----------------------------------------------------------------------------------

def differentiate(text: str) -> ToolResult:
    """Symbolic polynomial derivative: ``diff x^3+4x`` -> ``3x^2+4``."""
    parts = split_top_level(text, ",")
    if len(parts) not in (1, 2):
        raise ToolError("SYNTAX", "diff takes an expression and optional variable")
    parsed = _parse_high_degree(parts[0])
    if len(parts) == 2:
        var = parts[1].strip()
    else:
        var = parsed.variables[0] if parsed.variables else "x"
    if len(parsed.variables) > 1 and len(parts) == 1:
        raise ToolError("UNSUPPORTED", "specify variable for multivariate derivative")
    terms: dict = {}
    for monomial, coeff in parsed.polynomial.terms:
        mono_dict = dict(monomial)
        exp = mono_dict.get(var, 0)
        if exp <= 0:
            continue
        new_mono = []
        for k, v in monomial:
            if k == var:
                if exp - 1 > 0:
                    new_mono.append((k, exp - 1))
            else:
                new_mono.append((k, v))
        key = tuple(new_mono)
        terms[key] = terms.get(key, Fraction(0)) + coeff * exp
    deriv = Polynomial.from_terms(terms)
    out_text = format_polynomial(deriv, parsed.approx, parsed.decimal_input)
    return _ok("diff", out_text, parsed.approx, polynomial=deriv)


# ---- Tier 1.2: O08 High-degree expand, integrate, factor ---------------------------------------------------------

def expand_v2(text: str) -> ToolResult:
    parsed = _parse_high_degree(text, V2_MAX_DEGREE)
    out = format_polynomial(parsed.polynomial, parsed.approx, parsed.decimal_input)
    return _ok("expand", out, parsed.approx, polynomial=parsed.polynomial)


def factor_high_degree(text: str) -> ToolResult:
    """Factor even/cubic power substitutions like ``x^6-9`` -> ``(x^3-3)(x^3+3)`` or ``x^4-5x^2+4``."""
    parsed = _parse_high_degree(text, V2_MAX_DEGREE)
    poly = parsed.polynomial
    vars_ = poly.variables()
    if len(vars_) != 1:
        raise ToolError("UNSUPPORTED", "factor handles one variable")
    var = vars_[0]
    coeffs = univariate_coefficients(poly, var)
    deg = len(coeffs) - 1
    exps = [i for i, c in enumerate(coeffs) if c != 0]
    nonzero_exps = [e for e in exps if e > 0]
    g = 0
    for e in nonzero_exps:
        g = math.gcd(g, e)
    for d_sub in (2, 3, 4):
        if g % d_sub == 0 or (g > 1 and deg % d_sub == 0 and all(e % (deg // d_sub) == 0 for e in nonzero_exps)):
            stride = deg // d_sub if all(e % (deg // d_sub) == 0 for e in nonzero_exps) else g
            if stride > 1 and 2 <= deg // stride <= 4:
                sub_terms = {(((var, e // stride),) if e > 0 else ()): coeffs[e] for e in exps}
                sub_poly = Polynomial.from_terms(sub_terms)
                sub_expr = format_polynomial(sub_poly)
                res = run_tool_span(f"fac {sub_expr}")
                if res.code == "OK" and res.text != sub_expr:
                    lifted = re.sub(rf"\b{re.escape(var)}\^(\d+)", lambda m: f"{var}^{int(m.group(1)) * stride}", res.text)
                    lifted = re.sub(rf"\b{re.escape(var)}(?!\^)", f"{var}^{stride}", lifted)
                    return _ok("factor", lifted)
    raise ToolError("UNSUPPORTED", "cannot factor high-degree polynomial")


# ---- Tier 1.3: O03 Linear Inequalities ---------------------------------------------------------------------------

_INEQ_RE = re.compile(r"^(.*?)(<=|>=|<|>)(.*)$")


def solve_inequality(text: str) -> ToolResult:
    m = _INEQ_RE.match(text.strip())
    if not m:
        raise ToolError("SYNTAX", "expected inequality")
    lhs_s, op, rhs_s = m.group(1), m.group(2), m.group(3)
    lhs, rhs = parse_expression(lhs_s), parse_expression(rhs_s)
    diff = poly_subtract(lhs.polynomial, rhs.polynomial)
    vars_ = diff.variables()
    if len(vars_) != 1 or diff.degree() != 1:
        raise ToolError("UNSUPPORTED", "inequality solver supports linear 1-variable inequalities")
    var = vars_[0]
    b, a = univariate_coefficients(diff, var)  # a * var + b <op> 0
    bound = check(-b / a)
    if a < 0:
        op = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}[op]
    approx = lhs.approx or rhs.approx or display_is_rounded(bound, False, lhs.decimal_input or rhs.decimal_input)
    val_str = format_number(bound, approx, lhs.decimal_input or rhs.decimal_input)
    return _ok("solve", f"{var}{op}{val_str}", approx, value=bound)


# ---- Tier 1.4: O04 Absolute-Value Equations ----------------------------------------------------------------------

_ABS_PIPE_RE = re.compile(r"\|([^|]+)\|")
_ABS_FN_RE = re.compile(r"^abs\((.+)\)=(.+)$")


def solve_abs_equation(text: str) -> ToolResult:
    s = _ABS_PIPE_RE.sub(r"abs(\1)", text.strip())
    sides = split_top_level(s, "=")
    if len(sides) != 2:
        raise ToolError("SYNTAX", "expected equation")
    lhs_s, rhs_s = sides[0].strip(), sides[1].strip()
    if rhs_s.startswith("abs(") and not lhs_s.startswith("abs("):
        lhs_s, rhs_s = rhs_s, lhs_s
    m = _ABS_FN_RE.match(f"{lhs_s}={rhs_s}")
    if not m:
        raise ToolError("UNSUPPORTED", "abs equation must have form |expr|=c")
    inner_s, bound_s = m.group(1), m.group(2)
    bound_parsed = parse_expression(bound_s)
    if bound_parsed.variables:
        raise ToolError("UNSUPPORTED", "RHS of abs equation must be constant")
    c_val = bound_parsed.polynomial.constant_value()
    if c_val < 0:
        return _ok("solve", "no real solution", kind="none")
    r1 = run_tool_span(f"solve {inner_s}={bound_s}")
    if c_val == 0 or r1.code != "OK":
        return r1
    r2 = run_tool_span(f"solve {inner_s}=-({bound_s})")
    if r2.code != "OK":
        return r1
    roots = sorted({*(r1.detail.get("roots", [])), *(r2.detail.get("roots", []))}, key=lambda item: item[0])
    var = r1.text.split("=", 1)[0]
    parts = [f"{var}={format_number(val, flag, False)}" for val, flag in roots]
    return _ok("solve", " or ".join(parts), any(f for _, f in roots), kind="roots", roots=roots)


# ---- Tier 1.5: O05 Variables in a Denominator --------------------------------------------------------------------

_RAT_TERM_RE = re.compile(r"^([^/]+)/\(([^()]+)\)$|^([^/]+)/([a-z0-9]+)$")


def solve_rational_equation(text: str) -> ToolResult:
    """Clear simple polynomial denominators (e.g. ``x/(x-2)=4`` or ``1/x+1/3=5``) and filter extraneous roots."""
    sides = split_top_level(text.strip(), "=")
    if len(sides) != 2:
        raise ToolError("SYNTAX", "expected equation")
    # Collect top-level +/- terms across LHS - RHS
    raw_expr = f"({sides[0]})-({sides[1]})"
    # Extract denominators of the form /(expr) or /x
    denoms: list[Polynomial] = []
    for m in re.finditer(r"/\(([^()]+)\)|/([a-z]\b|\d+[a-z]\b)", raw_expr):
        d_str = m.group(1) or m.group(2)
        d_poly = parse_expression(d_str).polynomial
        if d_poly.variables():
            denoms.append(d_poly)
    if not denoms:
        raise ToolError("UNSUPPORTED", "could not isolate variable denominator")
    # Handle 2-side form A/B = C or A/B + C/D = E
    lhs_s, rhs_s = sides[0].strip(), sides[1].strip()
    if len(split_top_level(lhs_s, "/")) == 2 and len(split_top_level(lhs_s, "+")) == 1:
        num_s, den_s = split_top_level(lhs_s, "/")
        num_p = parse_expression(num_s).polynomial
        den_p = parse_expression(den_s).polynomial
        rhs_p = parse_expression(rhs_s).polynomial
        cleared = poly_subtract(num_p, poly_multiply(den_p, rhs_p))
        denoms = [den_p]
    else:
        # Handle 1/x + p/q = r style
        terms = split_top_level(lhs_s, "+")
        if len(terms) == 2 and "/" in terms[0]:
            n1_s, d1_s = split_top_level(terms[0], "/")
            n1_p, d1_p = parse_expression(n1_s).polynomial, parse_expression(d1_s).polynomial
            rest_p = poly_subtract(parse_expression(rhs_s).polynomial, parse_expression(terms[1]).polynomial)
            cleared = poly_subtract(n1_p, poly_multiply(d1_p, rest_p))
            denoms = [d1_p]
        else:
            raise ToolError("UNSUPPORTED", "unsupported rational equation structure")
    vars_ = cleared.variables()
    if len(vars_) != 1:
        raise ToolError("UNSUPPORTED", "rational solver supports one variable")
    var = vars_[0]
    res = _solve_univariate(cleared, var, False, False)
    if res.code != "OK" or res.detail.get("kind") != "roots":
        return res
    valid_roots = []
    for r_val, r_approx in res.detail["roots"]:
        if all(sum(c * (r_val ** dict(m).get(var, 0)) for m, c in dp.terms) != 0 for dp in denoms):
            valid_roots.append((r_val, r_approx))
    if not valid_roots:
        return _ok("solve", "no solution", kind="contradiction")
    parts = [f"{var}={format_number(val, flag, False)}" for val, flag in valid_roots]
    return _ok("solve", " or ".join(parts), any(f for _, f in valid_roots), kind="roots", roots=valid_roots)


# ---- Tier 1.6: O06 Radical Equations -----------------------------------------------------------------------------

_SQRT_EQ_RE = re.compile(r"^sqrt\((.+)\)=(.+)$")


def solve_radical_equation(text: str) -> ToolResult:
    sides = split_top_level(text.strip(), "=")
    if len(sides) != 2:
        raise ToolError("SYNTAX", "expected equation")
    lhs_s, rhs_s = sides[0].strip(), sides[1].strip()
    if rhs_s.startswith("sqrt(") and not lhs_s.startswith("sqrt("):
        lhs_s, rhs_s = rhs_s, lhs_s
    m = _SQRT_EQ_RE.match(f"{lhs_s}={rhs_s}")
    if not m:
        raise ToolError("UNSUPPORTED", "expected sqrt(P)=Q")
    rad_s, rhs_expr = m.group(1), m.group(2)
    rad_p = parse_expression(rad_s).polynomial
    rhs_p = parse_expression(rhs_expr).polynomial
    squared_diff = poly_subtract(rad_p, poly_multiply(rhs_p, rhs_p))
    vars_ = squared_diff.variables()
    if len(vars_) != 1:
        raise ToolError("UNSUPPORTED", "radical solver supports one variable")
    var = vars_[0]
    res = _solve_univariate(squared_diff, var, False, False)
    if res.code != "OK" or res.detail.get("kind") != "roots":
        return res
    valid = []
    for r_val, r_approx in res.detail["roots"]:
        q_val = sum(c * (r_val ** dict(mo).get(var, 0)) for mo, c in rhs_p.terms)
        p_val = sum(c * (r_val ** dict(mo).get(var, 0)) for mo, c in rad_p.terms)
        if q_val >= 0 and p_val >= 0 and abs(float(p_val) - float(q_val * q_val)) <= 1e-5:
            valid.append((r_val, r_approx))
    if not valid:
        return _ok("solve", "no real solution", kind="none")
    parts = [f"{var}={format_number(val, flag, False)}" for val, flag in valid]
    return _ok("solve", " or ".join(parts), any(f for _, f in valid), kind="roots", roots=valid)


# ---- Tier 2.7: O09 Irrational Cubics & Higher-Degree Real Roots --------------------------------------------------

def _bisect_root(coeffs: list[float], lo: float, hi: float, iters: int = 64) -> float:
    def eval_f(x: float) -> float:
        acc = 0.0
        for c in reversed(coeffs):
            acc = acc * x + c
        return acc

    flo, fhi = eval_f(lo), eval_f(hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fmid = eval_f(mid)
        if fmid == 0.0:
            return mid
        if (flo < 0.0 and fmid < 0.0) or (flo > 0.0 and fmid > 0.0):
            lo, flo = mid, fmid
        else:
            hi, fhi = mid, fmid
    return 0.5 * (lo + hi)


def solve_numeric_polynomial_roots(text: str) -> ToolResult:
    sides = split_top_level(text.strip(), "=")
    expr = f"({sides[0]})-({sides[1]})" if len(sides) == 2 else text.strip()
    parsed = _parse_high_degree(expr, V2_MAX_DEGREE)
    poly = parsed.polynomial
    vars_ = poly.variables()
    if len(vars_) != 1:
        raise ToolError("UNSUPPORTED", "numeric polynomial solver requires one variable")
    var = vars_[0]
    _, prim = primitive_part(univariate_coefficients(poly, var))
    rat_roots, cofactor = rational_roots(prim)
    roots: list[tuple[Fraction, bool]] = [(check(r), False) for r in sorted(set(rat_roots))]
    if len(cofactor) > 1:
        f_coeffs = [float(c) for c in cofactor]
        bound = 1.0 + max(abs(c) for c in f_coeffs[:-1]) / abs(f_coeffs[-1])
        n_grid = 2000
        xs = [-bound + 2.0 * bound * i / n_grid for i in range(n_grid + 1)]
        prev_x = xs[0]
        prev_y = sum(c * (prev_x ** idx) for idx, c in enumerate(f_coeffs))
        for x in xs[1:]:
            y = sum(c * (x ** idx) for idx, c in enumerate(f_coeffs))
            if prev_y == 0.0:
                _, frac = _fmt_float6(prev_x)
                roots.append((frac, True))
            elif (prev_y < 0.0 < y) or (prev_y > 0.0 > y):
                r_est = _bisect_root(f_coeffs, prev_x, x)
                _, frac = _fmt_float6(r_est)
                roots.append((frac, True))
            prev_x, prev_y = x, y
    if not roots:
        return _ok("solve", "no real solution", kind="none")
    roots.sort(key=lambda item: item[0])
    dedup: list[tuple[Fraction, bool]] = []
    for r_val, flag in roots:
        if not dedup or abs(r_val - dedup[-1][0]) > Fraction(1, 500_000):
            dedup.append((r_val, flag))
    parts = [f"{var}={format_number(val, flag, flag)}" for val, flag in dedup]
    return _ok("solve", " or ".join(parts), any(f for _, f in dedup), kind="roots", roots=dedup)


# ---- Tier 2.8: O14a Linear Systems with 4+ Unknowns --------------------------------------------------------------

def solve_linear_system_n(text: str) -> ToolResult:
    eq_strs = [e.strip() for e in split_top_level(text.strip(), ";") if e.strip()]
    if len(eq_strs) < 2:
        raise ToolError("SYNTAX", "expected system of equations")
    polys: list[Polynomial] = []
    all_vars: set[str] = set()
    for eq in eq_strs:
        sides = split_top_level(eq, "=")
        if len(sides) != 2:
            raise ToolError("SYNTAX", "each equation needs '='")
        p = poly_subtract(parse_expression(sides[0]).polynomial, parse_expression(sides[1]).polynomial)
        if p.degree() > 1:
            raise ToolError("UNSUPPORTED", "system is not linear")
        polys.append(p)
        all_vars.update(p.variables())
    vars_sorted = sorted(all_vars)
    n = len(vars_sorted)
    if len(polys) != n:
        raise ToolError("UNSUPPORTED", "need one equation for each unknown")
    # Build augmented matrix [A | b] over Fraction
    mat: list[list[Fraction]] = []
    for p in polys:
        row = [Fraction(0)] * (n + 1)
        for mono, coeff in p.terms:
            if not mono:
                row[n] = -coeff
            else:
                v_name = mono[0][0]
                row[vars_sorted.index(v_name)] = coeff
        mat.append(row)
    for col in range(n):
        pivot = next((r for r in range(col, n) if mat[r][col] != 0), None)
        if pivot is None:
            return _ok("solve", "no unique solution", kind="singular")
        mat[col], mat[pivot] = mat[pivot], mat[col]
        piv_val = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= piv_val
        for r in range(n):
            if r != col and mat[r][col] != 0:
                factor = mat[r][col]
                for j in range(col, n + 1):
                    mat[r][j] -= factor * mat[col][j]
    sol = [check(mat[i][n]) for i in range(n)]
    parts = [f"{v}={format_number(val, False, False)}" for v, val in zip(vars_sorted, sol)]
    return _ok("solve", ", ".join(parts), False, kind="system", values=dict(zip(vars_sorted, sol)))


# ---- Tier 2.9: O12 Statistics (`mean`, `var`, `sd`, `linreg`) ----------------------------------------------------

def stats_tool(kind: str, text: str) -> ToolResult:
    if kind == "linreg":
        pairs = re.findall(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", text)
        if not pairs:
            nums = [Fraction(s.strip()) for s in split_top_level(text, ",") if s.strip()]
            xs = [Fraction(i + 1) for i in range(len(nums))]
            ys = nums
        else:
            xs = [Fraction(a) for a, _ in pairs]
            ys = [Fraction(b) for _, b in pairs]
        if len(xs) < 2:
            raise ToolError("ERR", "linreg needs at least 2 points")
        n = Fraction(len(xs))
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx == 0:
            raise ToolError("ERR", "vertical line in linreg")
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        slope = check(sxy / sxx)
        intercept = check(my - slope * mx)
        poly = Polynomial.from_terms({(("x", 1),): slope, (): intercept})
        return _ok("linreg", f"y={format_polynomial(poly)}", False)

    vals = [ parse_expression(s).polynomial.constant_value() for s in split_top_level(text, ",") if s.strip() ]
    if not vals:
        raise ToolError("SYNTAX", "stats tool needs numbers")
    n = Fraction(len(vals))
    mean_v = check(sum(vals) / n)
    if kind == "mean":
        return _ok("mean", _fmt_frac(mean_v), display_is_rounded(mean_v, False, False), value=mean_v)
    var_v = check(sum((x - mean_v) ** 2 for x in vals) / n)
    if kind == "var":
        return _ok("var", _fmt_frac(var_v), display_is_rounded(var_v, False, False), value=var_v)
    if kind == "sd":
        sd_txt, sd_frac = _fmt_float6(math.sqrt(float(var_v)))
        return _ok("sd", sd_txt, True, value=sd_frac)
    raise ToolError("SYNTAX", f"unknown stats tool {kind}")


# ---- Tier 2.10: O11 Complex Numbers ------------------------------------------------------------------------------

def _format_complex(real: Fraction, imag: Fraction) -> str:
    r_str = format_number(real, False, False) if real != 0 else ""
    if imag == 0:
        return r_str or "0"
    abs_i = abs(imag)
    i_mag = "" if abs_i == 1 else format_number(abs_i, False, False)
    i_str = f"{i_mag}i"
    if not r_str:
        return f"-{i_str}" if imag < 0 else i_str
    sign = "+" if imag > 0 else "-"
    return f"{r_str}{sign}{i_str}"


def complex_eval_or_solve(text: str) -> ToolResult:
    s = text.strip()
    if s.startswith("solve "):
        eq = s[6:].strip()
        sides = split_top_level(eq, "=")
        diff = poly_subtract(parse_expression(sides[0]).polynomial, parse_expression(sides[1]).polynomial)
        vars_ = diff.variables()
        if len(vars_) != 1 or diff.degree() != 2:
            raise ToolError("UNSUPPORTED", "complex solver supports quadratics")
        var = vars_[0]
        _, prim = primitive_part(univariate_coefficients(diff, var))
        c, b, a = prim
        disc = b * b - 4 * a * c
        if disc >= 0:
            return run_tool_span(s)
        abs_d = -disc
        root_d = math.isqrt(abs_d)
        real_part = Fraction(-b, 2 * a)
        if root_d * root_d == abs_d:
            imag_part = Fraction(root_d, 2 * a)
            t1 = _format_complex(real_part, -imag_part)
            t2 = _format_complex(real_part, imag_part)
            return _ok("solve", f"{var}={t1} or {var}={t2}", False)
        _, imag_part = _fmt_float6(math.sqrt(abs_d) / (2 * a))
        t1 = _format_complex(real_part, -imag_part)
        t2 = _format_complex(real_part, imag_part)
        return _ok("solve", f"{var}={t1} or {var}={t2}", True)

    # Evaluate polynomial in `i` modulo i^2 + 1 = 0
    parsed = _parse_high_degree(s, V2_MAX_DEGREE)
    if set(parsed.variables) - {"i"}:
        raise ToolError("UNSUPPORTED", "complex arithmetic only allows variable i")
    coeffs = univariate_coefficients(parsed.polynomial, "i") if parsed.variables else [parsed.polynomial.constant_value()]
    real = Fraction(0)
    imag = Fraction(0)
    for exp, c in enumerate(coeffs):
        mod = exp % 4
        if mod == 0:
            real += c
        elif mod == 1:
            imag += c
        elif mod == 2:
            real -= c
        else:
            imag -= c
    return _ok("calc", _format_complex(check(real), check(imag)), parsed.approx)


# ---- Tier 2.11: O13 Matrices (`det`, `matmul`, `inv`) ------------------------------------------------------------

def _parse_matrix(text: str) -> list[list[Fraction]]:
    rows = re.findall(r"\[([^\[\]]+)\]", text.strip())
    if not rows:
        raise ToolError("SYNTAX", "invalid matrix format")
    mat = [[parse_expression(cell).polynomial.constant_value() for cell in split_top_level(r, ",")] for r in rows]
    cols = len(mat[0])
    if any(len(r) != cols for r in mat):
        raise ToolError("SYNTAX", "ragged matrix")
    return mat


def _format_matrix(mat: list[list[Fraction]]) -> str:
    return "[" + ",".join("[" + ",".join(format_number(check(v), False, False) for v in row) + "]" for row in mat) + "]"


def matrix_tool(kind: str, text: str) -> ToolResult:
    if kind == "matmul":
        parts = re.findall(r"(\[\s*\[.*?\]\s*\])", text)
        if len(parts) != 2:
            raise ToolError("SYNTAX", "matmul needs two matrices")
        A, B = _parse_matrix(parts[0]), _parse_matrix(parts[1])
        if len(A[0]) != len(B):
            raise ToolError("ERR", "incompatible matrix dimensions")
        C = [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]
        return _ok("matmul", _format_matrix(C))

    A = _parse_matrix(text)
    n = len(A)
    if any(len(r) != n for r in A):
        raise ToolError("ERR", "matrix must be square")
    if kind == "det":
        M = [list(r) for r in A]
        det = Fraction(1)
        for col in range(n):
            piv = next((r for r in range(col, n) if M[r][col] != 0), None)
            if piv is None:
                return _ok("det", "0", value=Fraction(0))
            if piv != col:
                M[col], M[piv] = M[piv], M[col]
                det = -det
            det *= M[col][col]
            for r in range(col + 1, n):
                factor = M[r][col] / M[col][col]
                for j in range(col, n):
                    M[r][j] -= factor * M[col][j]
        det = check(det)
        return _ok("det", format_number(det, False, False), value=det)

    if kind == "inv":
        aug = [list(A[i]) + [Fraction(int(i == j)) for j in range(n)] for i in range(n)]
        for col in range(n):
            piv = next((r for r in range(col, n) if aug[r][col] != 0), None)
            if piv is None:
                raise ToolError("ERR", "singular matrix")
            aug[col], aug[piv] = aug[piv], aug[col]
            pv = aug[col][col]
            aug[col] = [v / pv for v in aug[col]]
            for r in range(n):
                if r != col and aug[r][col] != 0:
                    f = aug[r][col]
                    aug[r] = [aug[r][j] - f * aug[col][j] for j in range(2 * n)]
        inv_mat = [row[n:] for row in aug]
        return _ok("inv", _format_matrix(inv_mat))
    raise ToolError("SYNTAX", f"unknown matrix tool {kind}")


# ---- Tier 3.12: O14b Nonlinear 2x2 Systems -----------------------------------------------------------------------

def solve_nonlinear_2x2(text: str) -> ToolResult:
    eqs = [e.strip() for e in split_top_level(text.strip(), ";") if e.strip()]
    if len(eqs) != 2:
        raise ToolError("UNSUPPORTED", "nonlinear solver expects 2 equations")
    polys = []
    for eq in eqs:
        s = split_top_level(eq, "=")
        polys.append(poly_subtract(parse_expression(s[0]).polynomial, parse_expression(s[1]).polynomial))
    vars_ = sorted(set(polys[0].variables()) | set(polys[1].variables()))
    if len(vars_) != 2:
        raise ToolError("UNSUPPORTED", "nonlinear solver expects 2 variables")
    vx, vy = vars_[0], vars_[1]
    if polys[0].degree() == 1:
        lin_p, nonlin_p = polys[0], polys[1]
    elif polys[1].degree() == 1:
        lin_p, nonlin_p = polys[1], polys[0]
    else:
        raise ToolError("UNSUPPORTED", "one equation must be linear")
    # Express vy = m * vx + c from lin_p = ax * vx + ay * vy + k = 0
    ax = sum(c for m, c in lin_p.terms if dict(m) == {vx: 1})
    ay = sum(c for m, c in lin_p.terms if dict(m) == {vy: 1})
    k0 = sum(c for m, c in lin_p.terms if not m)
    if ay == 0:
        raise ToolError("UNSUPPORTED", "linear equation must contain second variable")
    # Substitute vy = (-ax/ay) * vx + (-k0/ay) directly into nonlin_p
    vy_poly = Polynomial.from_terms({((vx, 1),): -ax / ay, (): -k0 / ay})
    sub_poly = Polynomial.constant(Fraction(0))
    for mono, coeff in nonlin_p.terms:
        term_p = Polynomial.constant(coeff)
        for v_name, exp in mono:
            base_p = vy_poly if v_name == vy else Polynomial.variable(v_name)
            for _ in range(exp):
                term_p = poly_multiply(term_p, base_p)
        sub_poly = poly_add(sub_poly, term_p)
    res_x = _solve_univariate(sub_poly, vx, False, False)
    if res_x.code != "OK" or res_x.detail.get("kind") != "roots":
        return res_x
    pairs = []
    for x_val, x_flag in res_x.detail["roots"]:
        y_val = check((-ax * x_val - k0) / ay)
        pairs.append(f"({vx}={format_number(x_val, x_flag, False)}, {vy}={format_number(y_val, x_flag, False)})")
    return _ok("solve", " or ".join(pairs), res_x.approx, kind="nonlinear_system")


# ---- Tier 3.13: O07 & O10 Trigonometry, Exponentials & Logarithms ------------------------------------------------

_TRIG_CALL_RE = re.compile(r"^(sin|cos|tan)\(([^()]+)\)$")
_LOG_CALL_RE = re.compile(r"^log\(([^(),]+),([^(),]+)\)$|^ln\(([^()]+)\)$")
_EXP_EQ_RE = re.compile(r"^(\d+)\^([a-z])=(\d+(?:\.\d+)?)$")
_LN_EQ_RE = re.compile(r"^ln\(([a-z])\)=([^=]+)$")
_TRIG_EQ_RE = re.compile(r"^(sin|cos|tan)\(([a-z])\)=([^=]+)$")


def transcendental_tool(text: str) -> ToolResult:
    s = text.strip()
    if s.startswith("solve "):
        eq = s[6:].strip()
        m_exp = _EXP_EQ_RE.match(eq)
        if m_exp:
            base, var, rhs = int(m_exp.group(1)), m_exp.group(2), float(m_exp.group(3))
            if base <= 1 or rhs <= 0:
                return _ok("solve", "no real solution", kind="none")
            val = math.log(rhs) / math.log(base)
            if abs(val - round(val)) < 1e-12:
                return _ok("solve", f"{var}={int(round(val))}", False)
            txt, frac = _fmt_float6(val)
            return _ok("solve", f"{var}={txt}", True, value=frac)
        m_ln = _LN_EQ_RE.match(eq)
        if m_ln:
            var = m_ln.group(1)
            rhs = float(parse_expression(m_ln.group(2)).polynomial.constant_value())
            txt, frac = _fmt_float6(math.exp(rhs))
            return _ok("solve", f"{var}={txt}", True, value=frac)
        m_trig = _TRIG_EQ_RE.match(eq)
        if m_trig:
            fn, var, rhs_s = m_trig.group(1), m_trig.group(2), m_trig.group(3)
            rhs = float(parse_expression(rhs_s).polynomial.constant_value())
            if fn in ("sin", "cos") and abs(rhs) > 1.0:
                return _ok("solve", "no real solution", kind="none")
            deg = math.degrees({"sin": math.asin, "cos": math.acos, "tan": math.atan}[fn](rhs))
            if abs(deg - round(deg)) < 1e-9:
                return _ok("solve", f"{var}={int(round(deg))}", False)
            txt, frac = _fmt_float6(deg)
            return _ok("solve", f"{var}={txt}", True, value=frac)

    m_t = _TRIG_CALL_RE.match(s)
    if m_t:
        fn, arg_s = m_t.group(1), m_t.group(2)
        deg = float(parse_expression(arg_s).polynomial.constant_value())
        rad = math.radians(deg)
        val = {"sin": math.sin, "cos": math.cos, "tan": math.tan}[fn](rad)
        for exact_f in (Fraction(0), Fraction(1, 2), Fraction(-1, 2), Fraction(1), Fraction(-1)):
            if abs(val - float(exact_f)) < 1e-12:
                return _ok("calc", format_number(exact_f, False, False), False, value=exact_f)
        txt, frac = _fmt_float6(val)
        return _ok("calc", txt, True, value=frac)

    m_l = _LOG_CALL_RE.match(s)
    if m_l:
        if m_l.group(3) is not None:
            arg = float(parse_expression(m_l.group(3)).polynomial.constant_value())
            if arg <= 0:
                raise ToolError("ERR", "log of non-positive number")
            val = math.log(arg)
        else:
            b = float(parse_expression(m_l.group(1)).polynomial.constant_value())
            arg = float(parse_expression(m_l.group(2)).polynomial.constant_value())
            if b <= 0 or b == 1 or arg <= 0:
                raise ToolError("ERR", "invalid log base or argument")
            val = math.log(arg) / math.log(b)
        if abs(val - round(val)) < 1e-12:
            f_val = Fraction(int(round(val)))
            return _ok("calc", str(f_val.numerator), False, value=f_val)
        txt, frac = _fmt_float6(val)
        return _ok("calc", txt, True, value=frac)
    raise ToolError("UNSUPPORTED", "unrecognized transcendental form")


# ---- Tier 3.14: O02 Elementary Non-Polynomial Integrals ----------------------------------------------------------

def integrate_elementary(text: str) -> ToolResult:
    parts = split_top_level(text.strip(), ",")
    if len(parts) not in (1, 3):
        raise ToolError("SYNTAX", "integrate takes expr or expr,a,b")
    expr = parts[0].strip().replace("*", "")
    definite = len(parts) == 3
    lo = float(parse_expression(parts[1]).polynomial.constant_value()) if definite else 0.0
    hi = float(parse_expression(parts[2]).polynomial.constant_value()) if definite else 0.0

    # 1. High-degree univariate polynomial integral (degree > 4)
    try:
        parsed = _parse_high_degree(parts[0], V2_MAX_DEGREE)
        if len(parsed.variables) <= 1:
            var = parsed.variables[0] if parsed.variables else "x"
            terms = {}
            for mono, coeff in parsed.polynomial.terms:
                exp = dict(mono).get(var, 0)
                terms[((var, exp + 1),)] = terms.get(((var, exp + 1),), Fraction(0)) + coeff / (exp + 1)
            anti = Polynomial.from_terms(terms)
            if not definite:
                body = format_polynomial(anti, parsed.approx, parsed.decimal_input)
                return _ok("integrate", ("C" if body == "0" else body + "+C"), parsed.approx, polynomial=anti)
            lo_f = parse_expression(parts[1]).polynomial.constant_value()
            hi_f = parse_expression(parts[2]).polynomial.constant_value()
            val = sum(c * (hi_f ** dict(m).get(var, 0) - lo_f ** dict(m).get(var, 0)) for m, c in anti.terms)
            return _ok("integrate", _fmt_frac(val), display_is_rounded(val, False, False), value=val)
    except ToolError:
        pass

    # 2. Elementary patterns: sin(kx), cos(kx), 1/x, sqrt(kx), e^(kx)
    m_sin = re.match(r"^(sin|cos)\((\d+)?([a-z])\)$", expr)
    if m_sin:
        fn, k_s, var = m_sin.group(1), m_sin.group(2), m_sin.group(3)
        k = int(k_s) if k_s else 1
        if definite:
            ant = (lambda x: -math.cos(k * x) / k) if fn == "sin" else (lambda x: math.sin(k * x) / k)
            txt, frac = _fmt_float6(ant(hi) - ant(lo))
            return _ok("integrate", txt, True, value=frac)
        coeff = "" if k == 1 else f"(1/{k})"
        out = f"-{coeff}cos({k if k > 1 else ''}{var})+C" if fn == "sin" else f"{coeff}sin({k if k > 1 else ''}{var})+C"
        return _ok("integrate", out, False)

    m_inv = re.match(r"^(\d+)?/([a-z])$", expr)
    if m_inv:
        k = int(m_inv.group(1)) if m_inv.group(1) else 1
        var = m_inv.group(2)
        if definite:
            if lo <= 0 or hi <= 0:
                raise ToolError("ERR", "integral crosses pole at 0")
            txt, frac = _fmt_float6(k * (math.log(hi) - math.log(lo)))
            return _ok("integrate", txt, True, value=frac)
        prefix = "" if k == 1 else str(k)
        return _ok("integrate", f"{prefix}ln(|{var}|)+C", False)

    m_sqrt = re.match(r"^sqrt\((\d+)?([a-z])\)$", expr)
    if m_sqrt:
        k = int(m_sqrt.group(1)) if m_sqrt.group(1) else 1
        var = m_sqrt.group(2)
        if definite:
            txt, frac = _fmt_float6((2.0 / 3.0) * math.sqrt(k) * (hi ** 1.5 - lo ** 1.5))
            return _ok("integrate", txt, True, value=frac)
        return _ok("integrate", f"(2/3)sqrt({k if k > 1 else ''}{var}^3)+C", False)

    m_exp = re.match(r"^e\^\(?(\d+)?([a-z])\)?$", expr)
    if m_exp:
        k = int(m_exp.group(1)) if m_exp.group(1) else 1
        var = m_exp.group(2)
        if definite:
            txt, frac = _fmt_float6((math.exp(k * hi) - math.exp(k * lo)) / k)
            return _ok("integrate", txt, True, value=frac)
        coeff = "" if k == 1 else f"(1/{k})"
        return _ok("integrate", f"{coeff}e^({k if k > 1 else ''}{var})+C", False)

    raise ToolError("UNSUPPORTED", "integrand not supported")


# ---- Unified v2 Dispatcher ---------------------------------------------------------------------------------------

def run_tool_span_v2(span_text: str, previous: ToolResult | None = None) -> ToolResult:
    """Run any v1 or v2 (Tiers 1–3) tool call and return a ``ToolResult``."""
    text = span_text.strip()
    if not text:
        return ToolResult("calc", "SYNTAX", "", tag="syntax")
    head, _, tail = text.partition(" ")
    tail = tail.strip()

    try:
        if head in ("diff", "differentiate", "deriv"):
            return differentiate(tail)
        if head in ("mean", "var", "sd", "linreg"):
            return stats_tool(head, tail)
        if head in ("det", "matmul", "inv"):
            return matrix_tool(head, tail)
    except ToolError as exc:
        return ToolResult(head, exc.code, "", reason=exc.reason)

    # First try standard v1 tool engine
    res = run_tool_span(text, previous)
    if res.code == "OK":
        return res

    # Route formerly UNSUPPORTED / SYNTAX calls through Tier 1–3 handlers
    try:
        if head == "solve":
            if any(op in tail for op in ("<=", ">=", "<", ">")):
                return solve_inequality(tail)
            if "|" in tail or "abs(" in tail:
                return solve_abs_equation(tail)
            if "sqrt(" in tail:
                return solve_radical_equation(tail)
            if any(fn in tail for fn in ("sin(", "cos(", "tan(", "ln(", "log(")) or re.search(r"\d+\^[a-z]", tail):
                return transcendental_tool(text)
            if ";" in tail:
                try:
                    return solve_linear_system_n(tail)
                except ToolError:
                    return solve_nonlinear_2x2(tail)
            if "/" in tail:
                try:
                    return solve_rational_equation(tail)
                except ToolError:
                    pass
            if res.tag == "irrational" or res.tag == "degree":
                return solve_numeric_polynomial_roots(tail)
            if res.code == "OK" and res.text == "no real solution":
                return complex_eval_or_solve(text)
        elif head in ("expand",):
            return expand_v2(tail)
        elif head in ("fac", "factor"):
            return factor_high_degree(tail)
        elif head in ("int", "integrate"):
            return integrate_elementary(tail)
        else:
            if re.search(r"(?<![a-z])i(?![a-z])", text):
                return complex_eval_or_solve(text)
            if any(fn in text for fn in ("sin(", "cos(", "tan(", "ln(", "log(")):
                return transcendental_tool(text)
    except ToolError as exc:
        return ToolResult(res.tool, exc.code, "", reason=exc.reason)
    return res

# EVOLVE-BLOCK-END

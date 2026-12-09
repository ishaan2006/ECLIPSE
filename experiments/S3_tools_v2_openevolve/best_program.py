"""Stage 3 v2 Extended Math & Science Tools — OpenEvolve Final (Iter 11 / best_program.py)."""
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

_FAST_NUM_RE = re.compile(r"^\s*(-?\d+(?:\.\d+|/\d+)?)\s*$")
_ELEM_DIFF_SIN_RE = re.compile(r"^(-?\d+)?\*?(sin|cos)\((\d+)?\*?([a-z])\)$")
_ELEM_DIFF_EXP_RE = re.compile(r"^(-?\d+)?\*?e\^\(?(-?\d+)?\*?([a-z])\)?$")
_ELEM_DIFF_LN_RE = re.compile(r"^(-?\d+)?\*?ln\(([a-z])\)$")
_EXP_VAR_RE = re.compile(r"\d+\^[a-z]")
_IMAG_UNIT_RE = re.compile(r"(?<![a-z])i(?![a-z])")
_HIGH_EXP_RE = re.compile(r"\^(?:[5-9]|\d{2,})")
_SPAN_CACHE: dict[str, ToolResult] = {}


def _fast_const_fraction(text: str) -> Fraction:
    """Fast-path integer/decimal/fraction string to Fraction without full polynomial parser."""
    m = _FAST_NUM_RE.match(text)
    if m is not None:
        return check(Fraction(m.group(1)))
    parsed = parse_expression(text)
    if parsed.variables:
        raise ToolError("UNSUPPORTED", "expected constant number")
    return parsed.polynomial.constant_value()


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


# ---- Tier 1.1: O01 Derivatives (Polynomial + Elementary) ---------------------------------------------------------

def differentiate(text: str) -> ToolResult:
    parts = split_top_level(text, ",")
    if len(parts) not in (1, 2):
        raise ToolError("SYNTAX", "diff takes an expression and optional variable")
    expr_s = parts[0].strip().replace(" ", "")

    m_sc = _ELEM_DIFF_SIN_RE.match(expr_s)
    if m_sc:
        a = int(m_sc.group(1)) if m_sc.group(1) not in (None, "", "+") else (-1 if m_sc.group(1) == "-" else 1)
        fn = m_sc.group(2)
        k = int(m_sc.group(3)) if m_sc.group(3) else 1
        var = m_sc.group(4)
        coef = a * k if fn == "sin" else -a * k
        out_fn = "cos" if fn == "sin" else "sin"
        c_str = "" if coef == 1 else ("-" if coef == -1 else str(coef))
        in_str = f"{k}{var}" if k != 1 else var
        return _ok("diff", f"{c_str}{out_fn}({in_str})", False)

    m_exp = _ELEM_DIFF_EXP_RE.match(expr_s)
    if m_exp:
        a = int(m_exp.group(1)) if m_exp.group(1) not in (None, "", "+") else (-1 if m_exp.group(1) == "-" else 1)
        k = int(m_exp.group(2)) if m_exp.group(2) not in (None, "", "+") else (-1 if m_exp.group(2) == "-" else 1)
        var = m_exp.group(3)
        coef = a * k
        c_str = "" if coef == 1 else ("-" if coef == -1 else str(coef))
        in_str = f"{k}{var}" if k != 1 else var
        return _ok("diff", f"{c_str}e^({in_str})", False)

    m_ln = _ELEM_DIFF_LN_RE.match(expr_s)
    if m_ln:
        a = int(m_ln.group(1)) if m_ln.group(1) not in (None, "", "+") else (-1 if m_ln.group(1) == "-" else 1)
        var = m_ln.group(2)
        return _ok("diff", f"{a}/{var}", False)

    parsed = _parse_high_degree(parts[0])
    var = parts[1].strip() if len(parts) == 2 else (parsed.variables[0] if parsed.variables else "x")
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


def _factor_sort_key(factor_str: str) -> tuple[int, int, str]:
    m_deg = re.search(r"\^(\d+)", factor_str)
    deg = int(m_deg.group(1)) if m_deg else 1
    return (deg, 0 if "+" in factor_str and "-" not in factor_str else 1, factor_str)


def factor_high_degree(text: str) -> ToolResult:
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
                    raw_factors = re.findall(r"\(([^()]+)\)", lifted)
                    final_factors: list[str] = []
                    for rf_str in raw_factors:
                        sub_r = run_tool_span(f"fac {rf_str}")
                        if sub_r.code == "OK" and sub_r.text.startswith("("):
                            final_factors.extend(re.findall(r"\(([^()]+)\)", sub_r.text))
                        else:
                            final_factors.append(rf_str)
                    if len(final_factors) > len(raw_factors):
                        final_factors.sort(key=_factor_sort_key)
                    return _ok("factor", "".join(f"({f})" for f in final_factors))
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
    b, a = univariate_coefficients(diff, var)
    bound = check(-b / a)
    if a < 0:
        op = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}[op]
    approx = lhs.approx or rhs.approx or display_is_rounded(bound, False, lhs.decimal_input or rhs.decimal_input)
    val_str = format_number(bound, approx, lhs.decimal_input or rhs.decimal_input)
    return _ok("solve", f"{var}{op}{val_str}", approx, value=bound)


# ---- Tier 1.4: O04 Absolute-Value Equations ----------------------------------------------------------------------

_ABS_PIPE_RE = re.compile(r"\|([^|]+)\|")
_ABS_TWO_RE = re.compile(r"^abs\(([^()]+)\)=abs\(([^()]+)\)$")
_ABS_ISOLATE_RE = re.compile(r"^(?:(-?\d+(?:\.\d+)?)\*?)?abs\(([^()]+)\)(?:([+-]\d+(?:\.\d+)?))?=(.+)$")


def solve_abs_equation(text: str) -> ToolResult:
    s = _ABS_PIPE_RE.sub(r"abs(\1)", text.strip().replace(" ", ""))
    m_two = _ABS_TWO_RE.match(s)
    if m_two:
        p1 = parse_expression(m_two.group(1)).polynomial
        p2 = parse_expression(m_two.group(2)).polynomial
        vars_ = sorted(set(p1.variables()) | set(p2.variables()))
        if len(vars_) != 1:
            raise ToolError("UNSUPPORTED", "abs equation requires 1 variable")
        var = vars_[0]
        r1 = _solve_univariate(poly_subtract(p1, p2), var, False, False)
        r2 = _solve_univariate(poly_add(p1, p2), var, False, False)
        roots = []
        for r in (r1, r2):
            if r.code == "OK" and r.detail.get("kind") == "roots":
                roots.extend(r.detail["roots"])
        roots = sorted(set(roots), key=lambda item: item[0])
        parts = [f"{var}={format_number(val, flag, False)}" for val, flag in roots]
        return _ok("solve", " or ".join(parts), any(f for _, f in roots), kind="roots", roots=roots)

    sides = split_top_level(s, "=")
    if len(sides) != 2:
        raise ToolError("SYNTAX", "expected equation")
    lhs_s, rhs_s = sides[0].strip(), sides[1].strip()
    if "abs(" in rhs_s and "abs(" not in lhs_s:
        lhs_s, rhs_s = rhs_s, lhs_s
    m = _ABS_ISOLATE_RE.match(f"{lhs_s}={rhs_s}")
    if not m:
        raise ToolError("UNSUPPORTED", "abs equation must have form a*|expr|+b=c")
    mult_s, inner_s, shift_s, bound_s = m.group(1), m.group(2), m.group(3), m.group(4)
    mult = Fraction(mult_s) if mult_s not in (None, "", "+") else (Fraction(-1) if mult_s == "-" else Fraction(1))
    shift = Fraction(shift_s) if shift_s else Fraction(0)
    c_val = (_fast_const_fraction(bound_s) - shift) / mult
    if c_val < 0:
        return _ok("solve", "no real solution", kind="none")
    inner_p = parse_expression(inner_s).polynomial
    vars_ = inner_p.variables()
    if len(vars_) != 1:
        raise ToolError("UNSUPPORTED", "abs equation requires 1 variable")
    var = vars_[0]
    r1 = _solve_univariate(poly_subtract(inner_p, Polynomial.constant(c_val)), var, False, False)
    if c_val == 0 or r1.code != "OK":
        return r1
    r2 = _solve_univariate(poly_add(inner_p, Polynomial.constant(c_val)), var, False, False)
    if r2.code != "OK":
        return r1
    roots = sorted({*(r1.detail.get("roots", [])), *(r2.detail.get("roots", []))}, key=lambda item: item[0])
    parts = [f"{var}={format_number(val, flag, False)}" for val, flag in roots]
    return _ok("solve", " or ".join(parts), any(f for _, f in roots), kind="roots", roots=roots)


# ---- Tier 1.5: O05 General Rational Equations --------------------------------------------------------------------

def _split_signed_terms(expr: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    depth = 0
    start = 0
    sign = 1
    s = expr.strip()
    if s.startswith("+"):
        s = s[1:].strip()
    elif s.startswith("-"):
        sign = -1
        s = s[1:].strip()
    for idx, ch in enumerate(s):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif depth == 0 and ch in "+-" and idx > start:
            out.append((sign, s[start:idx].strip()))
            sign = 1 if ch == "+" else -1
            start = idx + 1
    if start < len(s):
        out.append((sign, s[start:].strip()))
    return out


def solve_rational_equation(text: str) -> ToolResult:
    sides = split_top_level(text.strip(), "=")
    if len(sides) != 2:
        raise ToolError("SYNTAX", "expected equation")
    lhs_terms = _split_signed_terms(sides[0])
    rhs_terms = [(-sgn, t) for sgn, t in _split_signed_terms(sides[1])]
    all_terms = lhs_terms + rhs_terms

    frac_terms: list[tuple[Polynomial, Polynomial]] = []
    unique_denoms: dict[str, Polynomial] = {}
    for sgn, t_str in all_terms:
        parts = split_top_level(t_str, "/")
        if len(parts) == 1:
            num_p = parse_expression(parts[0]).polynomial
            den_p = Polynomial.constant(Fraction(1))
        elif len(parts) == 2:
            num_p = parse_expression(parts[0]).polynomial
            den_p = parse_expression(parts[1]).polynomial
            if den_p.variables():
                unique_denoms[format_polynomial(den_p)] = den_p
            else:
                c_den = den_p.constant_value()
                if c_den == 0:
                    raise ToolError("ERR", "division by zero")
                num_p = poly_multiply(num_p, Polynomial.constant(Fraction(1) / c_den))
                den_p = Polynomial.constant(Fraction(1))
        else:
            raise ToolError("UNSUPPORTED", "nested division in rational equation")
        if sgn < 0:
            num_p = poly_multiply(num_p, Polynomial.constant(Fraction(-1)))
        frac_terms.append((num_p, den_p))

    if not unique_denoms:
        raise ToolError("UNSUPPORTED", "no variable denominator")

    denom_list = list(unique_denoms.values())
    cleared = Polynomial.constant(Fraction(0))
    for num_p, den_p in frac_terms:
        term_poly = num_p
        den_key = format_polynomial(den_p) if den_p.variables() else ""
        for k_str, d_other in unique_denoms.items():
            if k_str != den_key:
                term_poly = poly_multiply(term_poly, d_other)
        cleared = poly_add(cleared, term_poly)

    vars_ = cleared.variables()
    if not vars_:
        return _ok("solve", "no solution", kind="contradiction")
    if len(vars_) != 1:
        raise ToolError("UNSUPPORTED", "rational solver supports one variable")
    var = vars_[0]
    res = _solve_univariate(cleared, var, False, False)
    if res.code != "OK" or res.detail.get("kind") != "roots":
        return res
    valid_roots = []
    for r_val, r_approx in res.detail["roots"]:
        if all(sum(c * (r_val ** dict(m).get(var, 0)) for m, c in dp.terms) != 0 for dp in denom_list):
            valid_roots.append((r_val, r_approx))
    if not valid_roots:
        return _ok("solve", "no solution", kind="contradiction")
    parts = [f"{var}={format_number(val, flag, False)}" for val, flag in valid_roots]
    return _ok("solve", " or ".join(parts), any(f for _, f in valid_roots), kind="roots", roots=valid_roots)


# ---- Tier 1.6: O06 Radical Equations -----------------------------------------------------------------------------

_SQRT_TWO_RE = re.compile(r"^sqrt\(([^()]+)\)=sqrt\(([^()]+)\)$")
_SQRT_ISOLATE_RE = re.compile(r"^(?:(-?\d+(?:\.\d+)?)\*?)?sqrt\(([^()]+)\)(?:([+-]\d+(?:\.\d+)?))?=(.+)$")


def solve_radical_equation(text: str) -> ToolResult:
    s = text.strip().replace(" ", "")
    m_two = _SQRT_TWO_RE.match(s)
    if m_two:
        p1 = parse_expression(m_two.group(1)).polynomial
        p2 = parse_expression(m_two.group(2)).polynomial
        diff = poly_subtract(p1, p2)
        vars_ = diff.variables()
        if len(vars_) != 1:
            raise ToolError("UNSUPPORTED", "radical solver supports one variable")
        var = vars_[0]
        res = _solve_univariate(diff, var, False, False)
        if res.code != "OK" or res.detail.get("kind") != "roots":
            return res
        valid = [
            (r_val, flag)
            for r_val, flag in res.detail["roots"]
            if sum(c * (r_val ** dict(mo).get(var, 0)) for mo, c in p1.terms) >= 0
        ]
        if not valid:
            return _ok("solve", "no real solution", kind="none")
        return _ok("solve", " or ".join(f"{var}={format_number(v, f, False)}" for v, f in valid), any(f for _, f in valid), kind="roots", roots=valid)

    sides = split_top_level(s, "=")
    if len(sides) != 2:
        raise ToolError("SYNTAX", "expected equation")
    lhs_s, rhs_s = sides[0].strip(), sides[1].strip()
    if "sqrt(" in rhs_s and "sqrt(" not in lhs_s:
        lhs_s, rhs_s = rhs_s, lhs_s
    m = _SQRT_ISOLATE_RE.match(f"{lhs_s}={rhs_s}")
    if not m:
        raise ToolError("UNSUPPORTED", "expected a*sqrt(P)+b=Q")
    mult_s, rad_s, shift_s, rhs_expr = m.group(1), m.group(2), m.group(3), m.group(4)
    mult = Fraction(mult_s) if mult_s not in (None, "", "+") else (Fraction(-1) if mult_s == "-" else Fraction(1))
    shift = Fraction(shift_s) if shift_s else Fraction(0)
    rad_p = parse_expression(rad_s).polynomial
    rhs_p = poly_multiply(
        poly_subtract(parse_expression(rhs_expr).polynomial, Polynomial.constant(shift)),
        Polynomial.constant(Fraction(1) / mult),
    )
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


# ---- Tier 2.7: O09 Fast Horner + Newton-Raphson with Safeguard ---------------------------------------------------

def _horner_f_and_df(rev_coeffs: list[float], x: float) -> tuple[float, float]:
    val = 0.0
    dval = 0.0
    for c in rev_coeffs:
        dval = dval * x + val
        val = val * x + c
    return val, dval


def _horner_eval(rev_coeffs: list[float], x: float) -> float:
    acc = 0.0
    for c in rev_coeffs:
        acc = acc * x + c
    return acc


def _refine_root_newton_bisect(rev_coeffs: list[float], lo: float, hi: float, flo: float) -> float:
    x = 0.5 * (lo + hi)
    for _ in range(12):
        fx, dfx = _horner_f_and_df(rev_coeffs, x)
        if abs(fx) <= 1e-12:
            return x
        if (flo < 0.0 and fx < 0.0) or (flo > 0.0 and fx > 0.0):
            lo, flo = x, fx
        else:
            hi = x
        if abs(dfx) > 1e-9:
            nx = x - fx / dfx
            if lo < nx < hi:
                x = nx
                continue
        x = 0.5 * (lo + hi)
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
        rev_coeffs = f_coeffs[::-1]
        lead = abs(f_coeffs[-1])
        bound = 1.0 + max(abs(c) for c in f_coeffs[:-1]) / lead
        n_grid = 48
        step = (2.0 * bound) / n_grid
        prev_x = -bound
        prev_y = _horner_eval(rev_coeffs, prev_x)
        for i in range(1, n_grid + 1):
            x = -bound + i * step
            y = _horner_eval(rev_coeffs, x)
            if prev_y == 0.0:
                _, frac = _fmt_float6(prev_x)
                roots.append((frac, True))
            elif (prev_y < 0.0 < y) or (prev_y > 0.0 > y):
                r_est = _refine_root_newton_bisect(rev_coeffs, prev_x, x, prev_y)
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

_LINREG_PAIR_RE = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")


def stats_tool(kind: str, text: str) -> ToolResult:
    if kind == "linreg":
        pairs = _LINREG_PAIR_RE.findall(text)
        if not pairs:
            nums = [_fast_const_fraction(s) for s in split_top_level(text, ",") if s.strip()]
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

    vals = [_fast_const_fraction(s) for s in split_top_level(text, ",") if s.strip()]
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
    if s.startswith(("solve ", "csolve ")):
        eq = s.split(" ", 1)[1].strip()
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
            return run_tool_span(f"solve {eq}")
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


# ---- Tier 2.11: O13 Matrices (`det`, `matmul`, `inv`) with 2x2 / 3x3 Closed-Form Fast Paths ---------------------

_MAT_ROW_RE = re.compile(r"\[([^\[\]]+)\]")
_MAT_PAIR_RE = re.compile(r"(\[\s*\[.*?\]\s*\])")


def _parse_matrix(text: str) -> list[list[Fraction]]:
    rows = _MAT_ROW_RE.findall(text.strip())
    if not rows:
        raise ToolError("SYNTAX", "invalid matrix format")
    mat = [[_fast_const_fraction(cell) for cell in r.split(",")] for r in rows]
    cols = len(mat[0])
    if any(len(r) != cols for r in mat):
        raise ToolError("SYNTAX", "ragged matrix")
    return mat


def _format_matrix(mat: list[list[Fraction]]) -> str:
    return "[" + ",".join("[" + ",".join(format_number(check(v), False, False) for v in row) + "]" for row in mat) + "]"


def matrix_tool(kind: str, text: str) -> ToolResult:
    if kind == "matmul":
        parts = _MAT_PAIR_RE.findall(text)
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
        if n == 2:
            det = check(A[0][0] * A[1][1] - A[0][1] * A[1][0])
            return _ok("det", format_number(det, False, False), value=det)
        if n == 3:
            det = check(
                A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
                - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
                + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])
            )
            return _ok("det", format_number(det, False, False), value=det)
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
        if n == 2:
            det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
            if det == 0:
                raise ToolError("ERR", "singular matrix")
            inv_2 = [[A[1][1] / det, -A[0][1] / det], [-A[1][0] / det, A[0][0] / det]]
            return _ok("inv", _format_matrix(inv_2))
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
    ax = sum(c for m, c in lin_p.terms if dict(m) == {vx: 1})
    ay = sum(c for m, c in lin_p.terms if dict(m) == {vy: 1})
    k0 = sum(c for m, c in lin_p.terms if not m)
    if ay == 0:
        raise ToolError("UNSUPPORTED", "linear equation must contain second variable")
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
            rhs = float(_fast_const_fraction(m_ln.group(2)))
            txt, frac = _fmt_float6(math.exp(rhs))
            return _ok("solve", f"{var}={txt}", True, value=frac)
        m_trig = _TRIG_EQ_RE.match(eq)
        if m_trig:
            fn, var, rhs_s = m_trig.group(1), m_trig.group(2), m_trig.group(3)
            rhs = float(_fast_const_fraction(rhs_s))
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
        deg = float(_fast_const_fraction(arg_s))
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
            arg = float(_fast_const_fraction(m_l.group(3)))
            if arg <= 0:
                raise ToolError("ERR", "log of non-positive number")
            val = math.log(arg)
        else:
            b = float(_fast_const_fraction(m_l.group(1)))
            arg = float(_fast_const_fraction(m_l.group(2)))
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

_INT_SIN_RE = re.compile(r"^(-?\d+)?(sin|cos)\((\d+)?([a-z])\)$")
_INT_INV_RE = re.compile(r"^(-?\d+)?/([a-z])$")
_INT_SQRT_RE = re.compile(r"^(-?\d+)?sqrt\((\d+)?([a-z])\)$")
_INT_EXP_RE = re.compile(r"^(-?\d+)?e\^\(?(\d+)?([a-z])\)?$")


def _format_coef_prefix(c: Fraction) -> str:
    if c == 1:
        return ""
    if c == -1:
        return "-"
    if c.denominator == 1:
        return str(c.numerator)
    return f"({c.numerator}/{c.denominator})" if c > 0 else f"-({-c.numerator}/{c.denominator})"


def integrate_elementary(text: str) -> ToolResult:
    parts = split_top_level(text.strip(), ",")
    if len(parts) not in (1, 3):
        raise ToolError("SYNTAX", "integrate takes expr or expr,a,b")
    expr = parts[0].strip().replace("*", "").replace(" ", "")
    definite = len(parts) == 3
    lo = float(_fast_const_fraction(parts[1])) if definite else 0.0
    hi = float(_fast_const_fraction(parts[2])) if definite else 0.0

    m_sin = _INT_SIN_RE.match(expr)
    if m_sin:
        a_s, fn, k_s, var = m_sin.group(1), m_sin.group(2), m_sin.group(3), m_sin.group(4)
        a = int(a_s) if a_s not in (None, "", "+") else (-1 if a_s == "-" else 1)
        k = int(k_s) if k_s else 1
        if definite:
            ant = (lambda x: -a * math.cos(k * x) / k) if fn == "sin" else (lambda x: a * math.sin(k * x) / k)
            txt, frac = _fmt_float6(ant(hi) - ant(lo))
            return _ok("integrate", txt, True, value=frac)
        c_frac = Fraction(-a, k) if fn == "sin" else Fraction(a, k)
        out_fn = "cos" if fn == "sin" else "sin"
        return _ok("integrate", f"{_format_coef_prefix(c_frac)}{out_fn}({k if k > 1 else ''}{var})+C", False)

    m_inv = _INT_INV_RE.match(expr)
    if m_inv:
        a_s, var = m_inv.group(1), m_inv.group(2)
        k = int(a_s) if a_s not in (None, "", "+") else (-1 if a_s == "-" else 1)
        if definite:
            if lo <= 0 or hi <= 0:
                raise ToolError("ERR", "integral crosses pole at 0")
            txt, frac = _fmt_float6(k * (math.log(hi) - math.log(lo)))
            return _ok("integrate", txt, True, value=frac)
        return _ok("integrate", f"{_format_coef_prefix(Fraction(k))}ln(|{var}|)+C", False)

    m_sqrt = _INT_SQRT_RE.match(expr)
    if m_sqrt:
        a_s, k_s, var = m_sqrt.group(1), m_sqrt.group(2), m_sqrt.group(3)
        a = int(a_s) if a_s not in (None, "", "+") else (-1 if a_s == "-" else 1)
        k = int(k_s) if k_s else 1
        if definite:
            txt, frac = _fmt_float6(a * (2.0 / 3.0) * math.sqrt(k) * (hi ** 1.5 - lo ** 1.5))
            return _ok("integrate", txt, True, value=frac)
        return _ok("integrate", f"{_format_coef_prefix(Fraction(2 * a, 3))}sqrt({k if k > 1 else ''}{var}^3)+C", False)

    m_exp = _INT_EXP_RE.match(expr)
    if m_exp:
        a_s, k_s, var = m_exp.group(1), m_exp.group(2), m_exp.group(3)
        a = int(a_s) if a_s not in (None, "", "+") else (-1 if a_s == "-" else 1)
        k = int(k_s) if k_s else 1
        if definite:
            txt, frac = _fmt_float6(a * (math.exp(k * hi) - math.exp(k * lo)) / k)
            return _ok("integrate", txt, True, value=frac)
        return _ok("integrate", f"{_format_coef_prefix(Fraction(a, k))}e^({k if k > 1 else ''}{var})+C", False)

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
        lo_f = _fast_const_fraction(parts[1])
        hi_f = _fast_const_fraction(parts[2])
        val = sum(c * (hi_f ** dict(m).get(var, 0) - lo_f ** dict(m).get(var, 0)) for m, c in anti.terms)
        return _ok("integrate", _fmt_frac(val), display_is_rounded(val, False, False), value=val)

    raise ToolError("UNSUPPORTED", "integrand not supported")


# ---- Unified v2 Dispatcher with Direct Fast-Path Routing & Caching -----------------------------------------------

def _run_tool_span_v2_uncached(text: str, previous: ToolResult | None = None) -> ToolResult:
    head, _, tail = text.partition(" ")
    tail = tail.strip()

    try:
        if head in ("diff", "differentiate", "deriv"):
            return differentiate(tail)
        if head == "csolve":
            return complex_eval_or_solve(text)
        if head in ("mean", "var", "sd", "linreg"):
            return stats_tool(head, tail)
        if head in ("det", "matmul", "inv"):
            return matrix_tool(head, tail)

        if head == "solve":
            if "<" in tail or ">" in tail:
                return solve_inequality(tail)
            if "|" in tail or "abs(" in tail:
                return solve_abs_equation(tail)
            if "sqrt(" in tail:
                return solve_radical_equation(tail)
            if any(fn in tail for fn in ("sin(", "cos(", "tan(", "ln(", "log(")) or _EXP_VAR_RE.search(tail):
                return transcendental_tool(text)
            if "/" in tail:
                return solve_rational_equation(tail)
            if ";" in tail and (tail.count(";") >= 3 or "*" in tail or "^" in tail):
                try:
                    return solve_linear_system_n(tail)
                except ToolError:
                    return solve_nonlinear_2x2(tail)
            if _HIGH_EXP_RE.search(tail):
                return solve_numeric_polynomial_roots(tail)

        elif head in ("int", "integrate") and (
            any(fn in tail for fn in ("sin(", "cos(", "sqrt(", "e^", "/")) or _HIGH_EXP_RE.search(tail)
        ):
            return integrate_elementary(tail)
        elif head == "expand" and _HIGH_EXP_RE.search(tail):
            return expand_v2(tail)
        elif head in ("fac", "factor") and _HIGH_EXP_RE.search(tail):
            return factor_high_degree(tail)
        elif not tail:
            if _IMAG_UNIT_RE.search(text):
                return complex_eval_or_solve(text)
            if any(fn in text for fn in ("sin(", "cos(", "tan(", "ln(", "log(")):
                return transcendental_tool(text)
    except ToolError as exc:
        return ToolResult(head, exc.code, "", reason=exc.reason)

    res = run_tool_span(text, previous)
    if res.code == "OK":
        return res

    try:
        if head == "solve":
            if ";" in tail:
                try:
                    return solve_linear_system_n(tail)
                except ToolError:
                    return solve_nonlinear_2x2(tail)
            if res.tag in ("irrational", "degree"):
                return solve_numeric_polynomial_roots(tail)
        elif head == "expand":
            return expand_v2(tail)
        elif head in ("fac", "factor"):
            return factor_high_degree(tail)
        elif head in ("int", "integrate"):
            return integrate_elementary(tail)
    except ToolError as exc:
        return ToolResult(res.tool, exc.code, "", reason=exc.reason)
    return res


def run_tool_span_v2(span_text: str, previous: ToolResult | None = None) -> ToolResult:
    """Run any v1 or v2 (Tiers 1–3) tool call and return a ``ToolResult``."""
    text = span_text.strip()
    if not text:
        return ToolResult("calc", "SYNTAX", "", tag="syntax")
    if previous is None and "ans" not in text:
        cached = _SPAN_CACHE.get(text)
        if cached is not None:
            return cached
        res = _run_tool_span_v2_uncached(text, None)
        if len(_SPAN_CACHE) >= 4096:
            _SPAN_CACHE.clear()
        _SPAN_CACHE[text] = res
        return res
    return _run_tool_span_v2_uncached(text, previous)

# EVOLVE-BLOCK-END

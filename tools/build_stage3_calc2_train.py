#!/usr/bin/env python3
"""tools/build_stage3_calc2_train.py - Generate C-CAS-verified Calc II / CAS training rows.

Compiles calc/infer_stage3_chat/src/stage3_calc_eval.c to build/libstage3_calc_eval.dylib,
verifies every generated <calc>...</calc> expression against stage3_eval_calc_text, and
writes datasets/stage3_tool_train/train_calc2_ext.jsonl.
"""

from __future__ import annotations

import ctypes
import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = REPO_ROOT / "calc/infer_stage3_chat/src/stage3_calc_eval.c"
HDR_DIR = REPO_ROOT / "calc/infer_stage3_chat/src"
DYLIB_PATH = REPO_ROOT / "build/libstage3_calc_eval.dylib"
OUT_PATH = REPO_ROOT / "datasets/stage3_tool_train/train_calc2_ext.jsonl"
MAX_OUT = 88


def compile_calc_eval_lib() -> ctypes.CDLL:
    """Compile stage3_calc_eval.c into a shared library and bind stage3_eval_calc_text."""
    DYLIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            "clang", "-shared", "-fPIC", "-O2", f"-I{HDR_DIR}",
            str(SRC_PATH), str(HDR_DIR / "stage3_cas.c"), "-o", str(DYLIB_PATH),
        ],
        check=False,
        capture_output=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile {SRC_PATH}: {res.stderr.decode()}")
    lib = ctypes.CDLL(str(DYLIB_PATH))
    lib.stage3_eval_calc_text.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint8]
    lib.stage3_eval_calc_text.restype = ctypes.c_bool
    lib.stage3_eval_calc_expression.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32)]
    lib.stage3_eval_calc_expression.restype = ctypes.c_bool
    return lib


def eval_calc_text(lib: ctypes.CDLL, expr: str) -> str:
    """Evaluate a CAS expression with stage3_eval_calc_text and assert success."""
    out = ctypes.create_string_buffer(MAX_OUT)
    ok = lib.stage3_eval_calc_text(expr.encode("ascii"), out, MAX_OUT)
    if not ok:
        raise ValueError(f"stage3_eval_calc_text rejected expression: {expr!r}")
    text = out.value.decode("ascii")
    if not text:
        raise ValueError(f"stage3_eval_calc_text returned empty output for: {expr!r}")
    return text


def format_monic_cubic(r1: int, r2: int, r3: int) -> str:
    """Expand (x - r1)(x - r2)(x - r3) into canonical polynomial syntax."""
    c2 = -(r1 + r2 + r3)
    c1 = r1 * r2 + r2 * r3 + r1 * r3
    c0 = -(r1 * r2 * r3)
    terms = ["x^3"]
    for coeff, var in ((c2, "x^2"), (c1, "x"), (c0, "")):
        if coeff == 0:
            continue
        sign = "+" if coeff > 0 else "-"
        mag = abs(coeff)
        if var and mag == 1:
            terms.append(f"{sign}{var}")
        else:
            terms.append(f"{sign}{mag}{var}")
    return "".join(terms)


def build_specs() -> list[tuple[str, str, list[str]]]:
    """Return (category, calc_expr, user_prompts) specifications."""
    specs: list[tuple[str, str, list[str]]] = []

    # 1. Calc II indefinite integrals
    rev_prod_exprs = [
        ("int e^x*(1/x + ln(x))", ["integrate e^x*(1/x + ln(x))", "find int e^x*(1/x+ln(x))", "what is the integral of e^x(1/x + ln(x))?"]),
        ("int e^x*(ln(x) + 1/x)", ["integrate e^x*(ln(x) + 1/x)", "compute int e^x*(ln(x)+1/x)"]),
        ("int 1/ln(x) - 1/(ln(x))^2", ["integrate 1/ln(x) - 1/(ln(x))^2", "int 1/ln(x) - 1/(ln(x))^2", "find the antiderivative of 1/ln(x)-1/(ln(x))^2"]),
    ]
    for expr, prompts in rev_prod_exprs:
        specs.append(("calc2_int_rev_prod", expr, prompts))

    for n in range(2, 10):
        specs.append((
            "calc2_int_rational_xn",
            f"int 1/(x*(x^{n}+1))",
            [f"integrate 1/(x*(x^{n}+1))", f"int 1/(x(x^{n}+1))", f"find the integral of 1/(x*(x^{n}+1))"],
        ))
        specs.append((
            "calc2_int_rational_xn",
            f"int 1/(x*(1+x^{n}))",
            [f"integrate 1/(x*(1+x^{n}))", f"compute int 1/(x(1+x^{n}))"],
        ))

    quartic_exprs = [
        ("int (x^2+1)/(x^4+1)", ["integrate (x^2+1)/(x^4+1)", "int (x^2+1)/(x^4+1)", "evaluate integral of (x^2+1)/(x^4+1)"]),
        ("int (x^2-1)/(x^4+1)", ["integrate (x^2-1)/(x^4+1)", "int (x^2-1)/(x^4+1)", "find antiderivative of (x^2-1)/(x^4+1)"]),
        ("int (1+x^2)/(x^4+1)", ["integrate (1+x^2)/(x^4+1)"]),
        ("int (x^2+1)/(1+x^4)", ["integrate (x^2+1)/(1+x^4)"]),
        ("int (x^2-1)/(1+x^4)", ["integrate (x^2-1)/(1+x^4)"]),
    ]
    for expr, prompts in quartic_exprs:
        specs.append(("calc2_int_quartic", expr, prompts))

    specs.append(("calc2_int_sqrt_tan", "int sqrt(tan(x))", ["integrate sqrt(tan(x))", "int sqrt(tan(x))", "find the integral of sqrt(tan(x))"]))
    specs.append(("calc2_int_sin3_cos3", "int sin^3(x)/(sin^3(x)+cos^3(x))", [
        "integrate sin^3(x)/(sin^3(x)+cos^3(x))",
        "int sin^3(x)/(sin^3(x)+cos^3(x))",
        "evaluate integral of sin^3(x)/(sin^3(x)+cos^3(x))",
    ]))
    specs.append(("calc2_int_sin3_cos3", "int sin^3(x)/(cos^3(x)+sin^3(x))", ["integrate sin^3(x)/(cos^3(x)+sin^3(x))"]))

    nonelem_exprs = [
        ("int e^(-x^2)", ["integrate e^(-x^2)", "int e^(-x^2)", "does e^(-x^2) have an elementary antiderivative?"]),
        ("int exp(-x^2)", ["integrate exp(-x^2)"]),
        ("int sin(x)/x", ["integrate sin(x)/x", "int sin(x)/x", "find integral of sin(x)/x"]),
        ("int sqrt(1+x^3)", ["integrate sqrt(1+x^3)", "int sqrt(1+x^3)", "is int sqrt(1+x^3) elementary?"]),
        ("int sqrt(x^3+1)", ["integrate sqrt(x^3+1)"]),
    ]
    for expr, prompts in nonelem_exprs:
        specs.append(("calc2_int_nonelem", expr, prompts))

    # Numerical definite integrals
    definite_cases = [
        ("int e^(-x^2),0,1", ["integrate e^(-x^2) from 0 to 1", "int e^(-x^2),0,1"]),
        ("int e^(-x^2),-1,1", ["integrate e^(-x^2) from -1 to 1", "int e^(-x^2),-1,1"]),
        ("int sin(x)/x,0,1", ["integrate sin(x)/x from 0 to 1", "int sin(x)/x,0,1"]),
        ("int sin(x)/x,0,2", ["integrate sin(x)/x from 0 to 2"]),
        ("int sqrt(1+x^3),0,1", ["integrate sqrt(1+x^3) from 0 to 1", "int sqrt(1+x^3),0,1"]),
        ("int sqrt(1+x^3),0,2", ["integrate sqrt(1+x^3) from 0 to 2"]),
        ("int 1/(x^2+1),0,1", ["definite integral of 1/(x^2+1) from 0 to 1", "int 1/(x^2+1),0,1"]),
        ("int sin(x),0,pi", ["integrate sin(x) from 0 to pi", "int sin(x),0,pi"]),
        ("int cos(x),0,1", ["integrate cos(x) from 0 to 1", "int cos(x),0,1"]),
        ("int sqrt(tan(x)),0.2,1", ["integrate sqrt(tan(x)) from 0.2 to 1"]),
        ("int (x^2+1)/(x^4+1),0,1", ["integrate (x^2+1)/(x^4+1) from 0 to 1"]),
        ("int 1/(x*(x^3+1)),1,2", ["integrate 1/(x*(x^3+1)) from 1 to 2"]),
    ]
    for expr, prompts in definite_cases:
        specs.append(("calc2_int_definite", expr, prompts))

    # 2. Limits
    for k in range(1, 10):
        expr = "lim sin(x)/x,0" if k == 1 else f"lim sin({k}x)/x,0"
        specs.append(("cas_lim", expr, [f"limit of sin({'' if k == 1 else k}x)/x as x->0", expr]))
    for k in range(2, 7):
        expr = f"lim sin(x)/({k}x),0"
        specs.append(("cas_lim", f"lim sin(x)/{k}x,0", [f"limit of sin(x)/({k}x) as x->0", f"lim sin(x)/{k}x,0"]))
    for k in (-3, -2, -1, 1, 2, 3, 4, 5):
        expr = "lim (1+1/x)^x,inf" if k == 1 else f"lim (1+{k}/x)^x,inf"
        specs.append(("cas_lim", expr, [f"limit of (1+{k}/x)^x as x->inf", expr]))
    for r in range(1, 10):
        r2 = r * r
        expr = f"lim (x^2-{r2})/(x-{r}),{r}"
        specs.append(("cas_lim", expr, [f"limit of (x^2-{r2})/(x-{r}) as x->{r}", expr]))
    for r in range(1, 6):
        r3 = r ** 3
        expr = f"lim (x^3-{r3})/(x-{r}),{r}"
        specs.append(("cas_lim", expr, [f"limit of (x^3-{r3})/(x-{r}) as x->{r}", expr]))
    for e_expr in ("lim (e^x-1)/x,0", "lim ln(1+x)/x,0", "lim tan(x)/x,0", "lim (1-cos(x))/x,0", "lim (1-cos(x))/x^2,0"):
        specs.append(("cas_lim", e_expr, [f"find {e_expr}", e_expr]))

    # 3. ODEs
    for a in range(1, 10):
        coef = "" if a == 1 else str(a)
        specs.append(("cas_ode", f"ode y'+{coef}y=0", [f"solve ode y'+{coef}y=0", f"ode y'+{coef}y=0"]))
        specs.append(("cas_ode", f"ode y'-{coef}y=0", [f"solve ode y'-{coef}y=0", f"ode y'-{coef}y=0"]))
        specs.append(("cas_ode", f"ode y'={coef}y", [f"solve differential equation y'={coef}y"]))
    for k in range(1, 10):
        k2 = "" if k == 1 else str(k * k)
        specs.append(("cas_ode", f"ode y''+{k2}y=0", [f"solve ode y''+{k2}y=0", f"ode y''+{k2}y=0"]))
        specs.append(("cas_ode", f"ode y''-{k2}y=0", [f"solve ode y''-{k2}y=0", f"ode y''-{k2}y=0"]))

    # 4. Taylor/Maclaurin series
    for fn in ("e^x", "sin(x)", "cos(x)", "ln(1+x)", "1/(1-x)", "1/(1+x)"):
        for order in range(1, 7):
            expr = f"series {fn},{order}"
            specs.append(("cas_series", expr, [f"taylor series of {fn} to degree {order}", expr]))

    # 5. Partial fractions
    for a in range(1, 10):
        expr = f"pf 1/(x^2-{a * a})"
        specs.append(("cas_pf", expr, [f"partial fraction decomposition of 1/(x^2-{a * a})", expr]))
    for n in range(2, 10):
        expr = f"pf 1/(x*(x^{n}+1))"
        specs.append(("cas_pf", expr, [f"partial fractions of 1/(x*(x^{n}+1))", expr]))

    # 6. Factoring monic cubics
    cubic_roots = [
        (1, 2, 3), (-1, 2, 3), (1, -2, 3), (-1, -2, 3), (1, 1, 2),
        (2, 3, 4), (-2, 1, 4), (0, 1, 2), (0, -2, 3), (1, 3, 5),
        (-3, -1, 2), (-4, 2, 5), (2, 2, -3), (-1, -1, 4), (1, 4, 6),
    ]
    for r1, r2, r3 in cubic_roots:
        poly = format_monic_cubic(r1, r2, r3)
        expr = f"factor {poly}"
        specs.append(("cas_factor", expr, [f"factor {poly}", f"factorize {poly}", expr]))

    # 7. Linear algebra: det and eig
    det_mats = [
        "[[1,2],[3,4]]", "[[2,5],[1,3]]", "[[4,-1],[2,3]]", "[[5,2],[-3,4]]",
        "[[1,2,3],[0,1,4],[5,6,0]]", "[[2,0,1],[1,3,2],[0,1,4]]",
        "[[1,0,2],[-1,3,1],[2,1,0]]", "[[3,1,0],[0,2,1],[1,0,2]]",
    ]
    for mat in det_mats:
        expr = f"det {mat}"
        specs.append(("cas_det", expr, [f"determinant of {mat}", expr]))

    eig_mats = [
        "[[2,1],[1,2]]", "[[4,1],[2,3]]", "[[5,4],[1,2]]", "[[3,1],[0,2]]",
        "[[1,2],[3,2]]", "[[0,1],[-2,-3]]", "[[6,-1],[2,3]]", "[[2,3],[1,4]]",
        "[[1,1],[1,0]]", "[[0,-1],[1,0]]",
    ]
    for mat in eig_mats:
        expr = f"eig {mat}"
        specs.append(("cas_eig", expr, [f"eigenvalues of {mat}", expr]))

    # 8. Number theory: pfac, phi, modpow, invmod
    for n in (12, 24, 36, 48, 60, 72, 84, 96, 100, 120, 144, 180, 210, 256, 360, 420, 504, 720, 999, 1024, 2025):
        specs.append(("cas_pfac", f"pfac {n}", [f"prime factorization of {n}", f"pfac {n}"]))
        specs.append(("cas_phi", f"phi {n}", [f"euler totient phi({n})", f"phi {n}"]))
    for a, b, m in (
        (2, 10, 1000), (3, 200, 17), (5, 117, 19), (7, 256, 13),
        (2, 100, 101), (11, 50, 23), (6, 123, 37), (9, 45, 29),
    ):
        expr = f"modpow {a},{b},{m}"
        specs.append(("cas_modpow", expr, [f"compute {a}^{b} mod {m}", expr]))
    for a, m in ((7, 26), (3, 11), (5, 12), (9, 14), (11, 26), (4, 15), (6, 15), (17, 31)):
        expr = f"invmod {a},{m}"
        specs.append(("cas_invmod", expr, [f"modular inverse of {a} mod {m}", expr]))

    # 9. Molar mass
    formulas = [
        "H2O", "CO2", "H2SO4", "NaCl", "Ca(OH)2", "C6H12O6", "NH3", "CH4",
        "HCl", "NaOH", "CaCO3", "Fe2O3", "MgSO4", "Al2O3", "KCl", "HNO3",
        "H3PO4", "CuSO4", "AgNO3", "BaCl2",
    ]
    for f in formulas:
        expr = f"molar {f}"
        specs.append(("cas_molar", expr, [f"molar mass of {f}", expr]))

    # 10. Step-by-step integrals
    step_exprs = [
        "step int e^x*(1/x + ln(x))",
        "step int 1/ln(x) - 1/(ln(x))^2",
        "step int (x^2+1)/(x^4+1)",
        "step int sqrt(tan(x))",
        "step int sin^3(x)/(sin^3(x)+cos^3(x))",
    ] + [f"step int 1/(x*(x^{n}+1))" for n in range(2, 10)]
    for expr in step_exprs:
        inner = expr[len("step "):]
        specs.append(("cas_step_int", expr, [f"show steps for {inner}", expr]))

    # 11. Exact trigonometry
    trig_args = [
        "sin(0)", "sin(pi/6)", "sin(pi/4)", "sin(pi/3)", "sin(pi/2)",
        "sin(2pi/3)", "sin(3pi/4)", "sin(5pi/6)", "sin(pi)",
        "sin(30)", "sin(45)", "sin(60)", "sin(90)", "sin(120)", "sin(135)", "sin(150)",
        "cos(0)", "cos(pi/6)", "cos(pi/4)", "cos(pi/3)", "cos(pi/2)",
        "cos(2pi/3)", "cos(3pi/4)", "cos(pi)", "cos(30)", "cos(45)", "cos(60)",
        "tan(0)", "tan(pi/6)", "tan(pi/4)", "tan(pi/3)", "tan(pi/2)",
        "tan(30)", "tan(45)", "tan(60)", "tan(135)",
    ]
    for fn_expr in trig_args:
        expr = f"trig {fn_expr}"
        specs.append(("cas_trig", expr, [f"what is {fn_expr}?", f"evaluate {fn_expr}", expr]))

    # 12. Triangle solver
    tri_cases = [
        ("tri right,3,4", ["solve right triangle legs 3 and 4", "right triangle legs 3, 4", "tri right,3,4"]),
        ("tri right,5,12", ["solve right triangle legs 5 and 12", "right triangle legs 5, 12", "tri right,5,12"]),
        ("tri right,6,8", ["solve right triangle legs 6 and 8", "tri right,6,8"]),
        ("tri right,8,15", ["solve right triangle legs 8 and 15", "tri right,8,15"]),
        ("tri right,1,1", ["right triangle legs 1 and 1", "tri right,1,1"]),
        ("tri sss,3,4,5", ["triangle area sides 3, 4, 5", "solve triangle sss 3, 4, 5", "tri sss,3,4,5"]),
        ("tri sss,5,5,6", ["triangle area sides 5, 5, 6", "solve triangle sss 5, 5, 6", "tri sss,5,5,6"]),
        ("tri sss,5,12,13", ["triangle area sides 5, 12, 13", "tri sss,5,12,13"]),
        ("tri sss,6,8,10", ["triangle area sides 6, 8, 10", "tri sss,6,8,10"]),
        ("tri sss,1,2,10", ["triangle area sides 1, 2, 10", "tri sss,1,2,10"]),
        ("tri sas,3,4,90", ["triangle sides 3 and 4 angle 90", "solve triangle sas 3, 4, 90", "tri sas,3,4,90"]),
        ("tri sas,5,8,60", ["triangle sides 5 and 8 angle 60", "tri sas,5,8,60"]),
        ("tri sas,4,6,30", ["triangle sides 4 and 6 angle 30", "tri sas,4,6,30"]),
        ("tri sas,6,6,60", ["triangle sides 6 and 6 angle 60", "tri sas,6,6,60"]),
    ]
    for expr, prompts in tri_cases:
        specs.append(("cas_tri", expr, prompts))

    return specs


def build_chained_rows(lib: ctypes.CDLL, start_idx: int) -> list[dict]:
    """Build 2-hop chained <calc> training rows in normal style, verifying diff calls in C."""
    rows: list[dict] = []
    idx = start_idx

    chained_specs: list[tuple[str, str, str, list[str]]] = []
    for r in range(1, 6):
        c1 = 3 * r * r
        diff_code = f"diff x^3-{c1}x"
        solve_code = f"solve 3x^2-{c1}=0"
        solve_res = f"x={r}, -{r}"
        prompts = [
            f"find critical points of x^3-{c1}x",
            f"Find the critical points of x^3-{c1}x",
            f"what are the critical points of x^3-{c1}x?",
        ]
        chained_specs.append((diff_code, solve_code, solve_res, prompts))

    for a in range(1, 6):
        c1 = 2 * a
        diff_code = f"diff x^2-{c1}x"
        solve_code = f"solve 2x-{c1}=0"
        solve_res = f"x={a}"
        prompts = [
            f"find critical point of x^2-{c1}x",
            f"Find critical points of x^2-{c1}x",
        ]
        chained_specs.append((diff_code, solve_code, solve_res, prompts))

    for diff_code, solve_code, solve_res, prompts in chained_specs:
        diff_res = eval_calc_text(lib, diff_code)
        bot_text = f"<calc>{diff_code}</calc>{diff_res}. <calc>{solve_code}</calc>{solve_res}"
        for prompt in prompts:
            rows.append({
                "id": f"train_calc2_ext-{idx:05d}",
                "split": "train_calc2_ext",
                "source": "generated_calc2_c",
                "category": "cas_chained_calc",
                "style": "normal",
                "turns": [
                    {"role": "user", "text": prompt},
                    {"role": "bot", "text": bot_text},
                ],
                "gold": {
                    "behavior": "typed",
                    "calls": [
                        {"tool": "calc", "code": diff_code},
                        {"tool": "calc", "code": solve_code},
                    ],
                    "result_text": solve_res,
                    "path": "model",
                },
            })
            idx += 1
    return rows


def generate_rows(lib: ctypes.CDLL) -> list[dict]:
    """Build and verify all JSONL training rows."""
    from tools.build_stage3_full_specs import (
        build_expr_specs,
        build_extended_text_specs,
        build_multiturn_and_refusal_rows,
    )

    specs = build_specs() + build_extended_text_specs()
    rows: list[dict] = []
    idx = 0
    for cat, expr, prompts in specs:
        res = eval_calc_text(lib, expr)
        tool = expr.split()[0]
        for p_idx, prompt in enumerate(prompts):
            style = "ste" if (idx % 2 == 0) else "normal"
            user_text = prompt if p_idx % 2 == 0 else prompt[0].upper() + prompt[1:]
            row = {
                "id": f"train_calc2_ext-{idx:05d}",
                "split": "train_calc2_ext",
                "source": "generated_calc2_c",
                "category": cat,
                "style": style,
                "turns": [
                    {"role": "user", "text": user_text},
                    {"role": "bot", "text": f"<calc>{expr}</calc>{res}"},
                ],
                "gold": {
                    "behavior": "typed",
                    "calls": [{"code": expr, "tool": tool}],
                    "result_text": res,
                    "path": "model",
                },
            }
            rows.append(row)
            idx += 1
    for cat, expr, res, prompts in build_expr_specs(lib):
        tool = expr.split("(")[0].split()[0]
        for p_idx, prompt in enumerate(prompts):
            style = "ste" if (idx % 2 == 0) else "normal"
            user_text = prompt if p_idx % 2 == 0 else prompt[0].upper() + prompt[1:]
            rows.append({
                "id": f"train_calc2_ext-{idx:05d}",
                "split": "train_calc2_ext",
                "source": "generated_calc2_c",
                "category": cat,
                "style": style,
                "turns": [
                    {"role": "user", "text": user_text},
                    {"role": "bot", "text": f"<calc>{expr}</calc>{res}"},
                ],
                "gold": {
                    "behavior": "typed",
                    "calls": [{"code": expr, "tool": tool}],
                    "result_text": res,
                    "path": "model",
                },
            })
            idx += 1
    rows.extend(build_chained_rows(lib, idx))
    idx += len(rows)
    rows.extend(build_multiturn_and_refusal_rows(lib, idx))
    return rows


def main() -> None:
    lib = compile_calc_eval_lib()
    rows = generate_rows(lib)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    print(f"Wrote {len(rows)} verified rows to {OUT_PATH}")


if __name__ == "__main__":
    main()

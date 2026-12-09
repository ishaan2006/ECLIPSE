"""tools/build_stage3_full_specs.py - Extended CAS, linear algebra, and multi-turn specs.

Complements tools/build_stage3_calc2_train.py so every C-CAS command (diff, IBP,
improper integrals, inhomogeneous ODEs, all 20+ linear algebra commands, expand,
at/eval, conv, 3x3/deg-3 solve, rational/int factor, isprime/gcd/lcm, ans
follow-ups, and refusal/ask rows) is verified against libstage3_calc_eval.dylib.
"""

from __future__ import annotations

import ctypes


def build_extended_text_specs() -> list[tuple[str, str, list[str]]]:
    """Return (category, calc_expr, user_prompts) specs for stage3_eval_calc_text."""
    specs: list[tuple[str, str, list[str]]] = []

    # 1. Standalone symbolic diff (product, quotient, chain, log, exp, poly)
    diff_cases = [
        ("diff ln(x)", ["differentiate ln(x)", "find d/dx of ln(x)", "derivative of ln(x)"]),
        ("diff 1/x", ["differentiate 1/x", "derivative of 1/x"]),
        ("diff 1/x^2", ["differentiate 1/x^2", "find d/dx(1/x^2)"]),
        ("diff 1/x^3", ["differentiate 1/x^3", "derivative of 1/x^3"]),
        ("diff 2^x", ["differentiate 2^x", "find d/dx of 2^x"]),
        ("diff 3^x", ["differentiate 3^x", "derivative of 3^x"]),
        ("diff e^(x^2)*cos(x)", ["differentiate e^(x^2)*cos(x)", "find d/dx of e^(x^2)*cos(x)"]),
        ("diff sin(x^2)/(1+x)", ["differentiate sin(x^2)/(1+x)", "derivative of sin(x^2)/(1+x)"]),
        ("diff sqrt(x^2+1)", ["differentiate sqrt(x^2+1)", "find d/dx of sqrt(x^2+1)"]),
        ("diff x^3-4x^2+5x-2", ["differentiate x^3-4x^2+5x-2", "derivative of x^3-4x^2+5x-2"]),
        ("diff sin(3x)", ["differentiate sin(3x)", "find d/dx of sin(3x)"]),
        ("diff cos(2x)", ["differentiate cos(2x)", "derivative of cos(2x)"]),
        ("diff e^(2x)*sin(x)", ["differentiate e^(2x)*sin(x)", "find d/dx of e^(2x)*sin(x)"]),
    ]
    for expr, prompts in diff_cases:
        specs.append(("cas_diff", expr, [*prompts, expr]))

    # 2. Integration by parts & improper/special integrals
    ibp_and_improper = [
        ("int x*sin(x)", ["integrate x*sin(x)", "find integral of x*sin(x)"]),
        ("int x^2*sin(x)", ["integrate x^2*sin(x)", "find integral of x^2*sin(x)"]),
        ("int cos(2x)*x", ["integrate x*cos(2x)", "integrate cos(2x)*x"]),
        ("int x*e^(-2x)", ["integrate x*e^(-2x)", "find integral of x*e^(-2x)"]),
        ("int x*e^x", ["integrate x*e^x", "find integral of x*e^x"]),
        ("int x^2*e^x", ["integrate x^2*e^x", "find integral of x^2*e^x"]),
        ("int sin(x)/x,0,inf", ["integrate sin(x)/x from 0 to inf", "dirichlet integral sin(x)/x from 0 to inf"]),
        ("int e^(-x^2),0,inf", ["integrate e^(-x^2) from 0 to inf", "gaussian integral from 0 to inf"]),
        ("int exp(-x^2),(-inf),(inf)", ["integrate exp(-x^2) from -inf to inf", "gaussian integral over all reals"]),
        ("lim sin(x)/x,inf", ["limit of sin(x)/x as x->inf", "lim sin(x)/x,inf"]),
    ]
    for expr, prompts in ibp_and_improper:
        specs.append(("calc2_int_ibp_improper", expr, [*prompts, expr]))

    # 3. Inhomogeneous ODEs
    inhom_odes = [
        ("ode y'+3y=2", ["solve ode y'+3y=2", "solve differential equation y'+3y=2"]),
        ("ode y'+2y=5", ["solve ode y'+2y=5", "solve y'+2y=5"]),
        ("ode y'-2y=e^(2x)", ["solve ode y'-2y=e^(2x)", "solve y'-2y=e^(2x)"]),
        ("ode y'+2y=e^x", ["solve ode y'+2y=e^x", "solve y'+2y=e^x"]),
        ("ode y'-3y=e^x", ["solve ode y'-3y=e^x", "solve y'-3y=e^x"]),
    ]
    for expr, prompts in inhom_odes:
        specs.append(("cas_ode_inhom", expr, [*prompts, expr]))

    # 4. Exact Linear Algebra (diverse matrices & natural-language phrasings per command)
    sq2_mats = [
        "[[1,2],[3,5]]", "[[2,1],[1,2]]", "[[4,1],[2,3]]", "[[3,2],[1,4]]",
        "[[5,2],[1,3]]", "[[2,5],[1,3]]", "[[4,-1],[2,3]]", "[[6,1],[2,4]]",
    ]
    rect_mats = [
        "[[1,2,3],[4,5,6]]", "[[1,0,2],[0,1,3]]", "[[2,4,6],[1,2,3]]",
        "[[1,2,0],[2,4,1]]", "[[0,2,4],[1,3,7]]", "[[1,1,2],[2,2,4]]",
    ]
    for mat in sq2_mats:
        specs.append(("cas_linalg_det", f"det {mat}", [f"determinant of {mat}", f"find det({mat})", f"compute the determinant of {mat}"]))
        specs.append(("cas_linalg_trace", f"trace {mat}", [f"trace of {mat}", f"find trace({mat})", f"compute the trace of {mat}"]))
        specs.append(("cas_linalg_inv", f"inv {mat}", [f"inverse of {mat}", f"find the matrix inverse of {mat}", f"invert {mat}"]))
        specs.append(("cas_linalg_lu", f"lu {mat}", [f"LU decomposition of {mat}", f"LU factorization of {mat}", f"find LU of {mat}"]))
        specs.append(("cas_linalg_qr", f"qr {mat}", [f"QR decomposition of {mat}", f"QR factorization of {mat}", f"find QR of {mat}"]))
        specs.append(("cas_linalg_charpoly", f"charpoly {mat}", [f"characteristic polynomial of {mat}", f"find charpoly of {mat}"]))
        specs.append(("cas_linalg_rank", f"rank {mat}", [f"rank of {mat}", f"find rank of matrix {mat}"]))
        specs.append(("cas_linalg_rref", f"rref {mat}", [f"rref of {mat}", f"reduced row echelon form of {mat}"]))
    for mat in rect_mats:
        specs.append(("cas_linalg_rref", f"rref {mat}", [f"reduced row echelon form of {mat}", f"row reduce {mat}", f"rref of {mat}"]))
        specs.append(("cas_linalg_rank", f"rank {mat}", [f"rank of matrix {mat}", f"what is the rank of {mat}"]))
        specs.append(("cas_linalg_null", f"null {mat}", [f"null space of {mat}", f"null space basis of {mat}", f"kernel of {mat}"]))
        specs.append(("cas_linalg_rowspace", f"rowspace {mat}", [f"row space of {mat}", f"row space basis of {mat}"]))
        specs.append(("cas_linalg_colspace", f"colspace {mat}", [f"column space of {mat}", f"column space basis of {mat}"]))
        specs.append(("cas_linalg_trans", f"trans {mat}", [f"transpose of {mat}", f"find transpose({mat})"]))
        specs.append(("cas_linalg_linsolve", f"linsolve {mat}", [f"solve linear system {mat}", f"solve augmented matrix {mat}"]))
    for vpair in (
        ("[[1,2]],[[3,4]]", "[1,2]", "[3,4]"),
        ("[[2,-1]],[[4,5]]", "[2,-1]", "[4,5]"),
        ("[[1,3]],[[2,6]]", "[1,3]", "[2,6]"),
        ("[[3,1]],[[1,-2]]", "[3,1]", "[1,-2]"),
        ("[[5,2]],[[1,4]]", "[5,2]", "[1,4]"),
    ):
        arg, v1, v2 = vpair
        specs.append(("cas_linalg_dot", f"dot {arg}", [f"dot product of {v1} and {v2}", f"dot product of {arg}", f"dot {arg}"]))
        specs.append(("cas_linalg_proj", f"proj {arg}", [f"projection of {v1} onto {v2}", f"project {v1} onto {v2}", f"proj {arg}"]))
    for v3pair in (
        ("[[1,0,0]],[[0,1,0]]", "[1,0,0]", "[0,1,0]"),
        ("[[1,2,3]],[[4,5,6]]", "[1,2,3]", "[4,5,6]"),
        ("[[2,1,-1]],[[1,0,3]]", "[2,1,-1]", "[1,0,3]"),
    ):
        arg, v1, v2 = v3pair
        specs.append(("cas_linalg_cross", f"cross {arg}", [f"cross product of {v1} and {v2}", f"cross {arg}"]))
    for vec in ("[[1,1]]", "[[3,4]]", "[[3/2,2]]", "[[5,12]]", "[[1,2,2]]"):
        specs.append(("cas_linalg_norm", f"norm {vec}", [f"norm of {vec}", f"magnitude of vector {vec}", f"norm {vec}"]))
    for mat_pair in (
        "[[1,2],[3,4]],[[5,6],[7,8]]",
        "[[2,0],[1,3]],[[1,4],[2,1]]",
        "[[1/3,-1]],[[1/6,3]]",
    ):
        specs.append(("cas_linalg_madd", f"madd {mat_pair}", [f"add matrices {mat_pair}", f"matrix sum {mat_pair}"]))
        specs.append(("cas_linalg_msub", f"msub {mat_pair}", [f"subtract matrices {mat_pair}", f"matrix difference {mat_pair}"]))
        if "1/3" not in mat_pair:
            specs.append(("cas_linalg_mmul", f"mmul {mat_pair}", [f"multiply matrices {mat_pair}", f"matrix product {mat_pair}"]))

    linalg_cases = [
        ("rref [[1/2,1],[0,0]]", ["rref of [[1/2,1],[0,0]]", "rref [[1/2,1],[0,0]]"]),
        ("inv [[2,0,0],[0,3,0],[0,0,1/2]]", ["matrix inverse of [[2,0,0],[0,3,0],[0,0,1/2]]"]),
        ("inv [[1,2],[2,4]]", ["find inverse of [[1,2],[2,4]]", "inv [[1,2],[2,4]]"]),
        ("linsolve [[1,1,1],[2,2,3]]", ["solve augmented matrix [[1,1,1],[2,2,3]]"]),
        ("null [[1,0],[0,1]]", ["null space of [[1,0],[0,1]]"]),
        ("eigenspace [[2,1],[1,2]],3", ["eigenspace of [[2,1],[1,2]] for eigenvalue 3", "eigenspace [[2,1],[1,2]],3"]),
        ("lsq [[1,1],[1,3],[1,4]]", ["least squares solution for [[1,1],[1,3],[1,4]]", "lsq [[1,1],[1,3],[1,4]]"]),
        ("proj [[2,3]],[[0,0]]", ["project [2,3] onto [0,0]"]),
        ("orth [[1,1,2],[1,0,1]]", ["gram-schmidt orthogonalization of [[1,1,2],[1,0,1]]", "orth [[1,1,2],[1,0,1]]"]),
        ("charpoly [[1,0,0],[0,2,0],[0,0,3]]", ["characteristic polynomial of [[1,0,0],[0,2,0],[0,0,3]]", "charpoly [[1,0,0],[0,2,0],[0,0,3]]"]),
        ("det [[1/2,0],[0,2/3]]", ["determinant of [[1/2,0],[0,2/3]]"]),
        ("det [[0,1,0,0],[1,0,0,0],[0,0,3,0],[0,0,0,2]]", ["determinant of 4x4 matrix [[0,1,0,0],[1,0,0,0],[0,0,3,0],[0,0,0,2]]"]),
        ("eig [[1,2,0],[0,2,0],[0,0,3]]", ["eigenvalues of 3x3 [[1,2,0],[0,2,0],[0,0,3]]"]),
        ("diag [[1,2],[0,3]],1,3", ["diagonalize [[1,2],[0,3]] with eigenvalues 1,3", "diag [[1,2],[0,3]],1,3"]),
        ("diag [[2,1],[0,2]],2", ["diagonalize [[2,1],[0,2]] with eigenvalue 2"]),
        ("diag [[2,0],[0,2]],2", ["diagonalize [[2,0],[0,2]]"]),
    ]
    for expr, prompts in linalg_cases:
        specs.append(("cas_linalg", expr, prompts))

    # 5. Newly unified C-CAS tools: expand, at/eval, conv, solve (3x3, deg3, ineq, quad), factor (int, rat)
    unified_cases = [
        ("expand (x+2)*(x-3)", ["expand (x+2)*(x-3)", "multiply out (x+2)(x-3)"]),
        ("expand (x+1)^3", ["expand (x+1)^3", "expand (x+1) cubed"]),
        ("expand (2x-1)(x+4)", ["expand (2x-1)(x+4)"]),
        ("expand (x-5)^2", ["expand (x-5)^2"]),
        ("at x^2+1,x=3", ["evaluate x^2+1 at x=3", "at x^2+1,x=3"]),
        ("eval 2x+1,x=1/2", ["evaluate 2x+1 at x=1/2", "eval 2x+1,x=1/2"]),
        ("at x^3-2x+5,x=-2", ["evaluate x^3-2x+5 when x=-2"]),
        ("conv 100 cm in", ["convert 100 cm to inches", "conv 100 cm in"]),
        ("conv 50 kg lb", ["convert 50 kg to lb", "50 kg in pounds"]),
        ("conv 100 c f", ["convert 100 c to f", "100 celsius in fahrenheit"]),
        ("conv 32 f c", ["convert 32 f to c"]),
        ("conv 10 km mi", ["convert 10 km to miles"]),
        ("conv 5 gal l", ["convert 5 gallons to liters"]),
        ("conv 60 mph kph", ["convert 60 mph to kph"]),
        ("conv 2 yr day", ["convert 2 years to days"]),
        ("solve x+y+z=6; 2x-y+z=3; x+2y-z=2", ["solve system x+y+z=6; 2x-y+z=3; x+2y-z=2"]),
        ("solve 2x+y=5; x-y=1", ["solve 2x+y=5; x-y=1"]),
        ("solve x^3-6x^2+11x-6=0", ["solve cubic x^3-6x^2+11x-6=0"]),
        ("solve -2x<1", ["solve inequality -2x<1"]),
        ("solve 3x+2>=11", ["solve inequality 3x+2>=11"]),
        ("solve x^2=2", ["solve x^2=2"]),
        ("solve x^2+1=0", ["solve x^2+1=0"]),
        ("solve 2x^2+x=1", ["solve 2x^2+x=1"]),
        ("factor 360", ["factor 360", "prime factor 360"]),
        ("factor 2x^2+5x+2", ["factor 2x^2+5x+2"]),
        ("factor 3x^2-x-2", ["factor 3x^2-x-2"]),
    ]
    for expr, prompts in unified_cases:
        specs.append(("cas_unified_c", expr, prompts))

    # 6. Word-problem translation boosters (system_word, quadratic_word, linear_word, evaluate_word)
    for s_val, d_val in ((42, 6), (50, 14), (65, 11), (84, 18), (95, 25), (120, 32), (37, 9), (73, 15)):
        expr = f"solve x+y={s_val}; x-y={d_val}"
        specs.append((
            "word_system_boost",
            expr,
            [
                f"the sum of two numbers is {s_val} and their difference is {d_val}. find the numbers",
                f"two numbers add up to {s_val} and differ by {d_val}. what are they?",
                f"find x and y if x plus y is {s_val} and x minus y is {d_val}",
            ],
        ))
    for a1, b1, c1, a2, b2, c2 in (
        (2, 1, 17, 1, -1, 4),
        (3, 2, 23, 1, 1, 9),
        (2, 3, 29, 1, -2, -3),
        (4, 1, 25, 2, -1, 5),
        (5, 2, 34, 1, 1, 10),
        (3, 4, 38, 2, -1, 7),
    ):
        expr = f"solve {a1}x+{b1}y={c1}; {a2}x{'+' if b2 >= 0 else ''}{b2}y={c2}"
        specs.append((
            "word_system_boost",
            expr,
            [
                f"twice x plus y is {c1} and x minus y is {c2}" if (a1, b1, a2, b2) == (2, 1, 1, -1)
                else f"solve the word problem: {a1} times the first plus {b1} times the second is {c1}, and {a2} times the first {'plus' if b2 >= 0 else 'minus'} {abs(b2)} times the second is {c2}",
                f"if {a1}x + {b1}y = {c1} and {a2}x {'+' if b2 >= 0 else '-'} {abs(b2)}y = {c2}, find x and y",
            ],
        ))

    for p_sum, prod in ((10, 21), (12, 35), (15, 56), (11, 24), (14, 48), (13, 40), (16, 63), (9, 18)):
        expr = f"solve x^2-{p_sum}x+{prod}=0"
        specs.append((
            "word_quad_boost",
            expr,
            [
                f"a rectangle has perimeter {2 * p_sum} and area {prod}. find its side lengths",
                f"find two numbers whose sum is {p_sum} and product is {prod}",
            ],
        ))
    for diff, prod in ((3, 40), (4, 45), (5, 36), (6, 55), (2, 63), (7, 60)):
        expr = f"solve x^2+{diff}x-{prod}=0"
        specs.append((
            "word_quad_boost",
            expr,
            [
                f"a rectangle is {diff} cm longer than it is wide and has area {prod} cm^2. find the width",
                f"a number times {diff} more than itself is {prod}. find the number",
            ],
        ))

    for m, b, y in ((3, 7, 25), (4, -5, 23), (5, 12, 47), (6, 9, 51), (2, 15, 39), (7, -4, 38)):
        expr = f"solve {m}x{'+' if b >= 0 else ''}{b}={y}"
        specs.append((
            "word_linear_boost",
            expr,
            [
                f"{m} times a number {'plus' if b >= 0 else 'minus'} {abs(b)} equals {y}. what is the number?",
                f"a taxi charges ${abs(b)} base plus ${m} per mile. if the fare is ${y}, how many miles?",
            ],
        ))

    for a, b, c, xv in ((2, 3, -1, 4), (3, -2, 5, 3), (1, 4, -7, 5), (4, -1, 2, -2), (5, 0, -9, 3)):
        poly = f"{'' if a == 1 else a}x^2{'+' if b >= 0 else ''}{b}x{'+' if c >= 0 else ''}{c}".replace("+0x", "")
        expr = f"at {poly},x={xv}"
        specs.append((
            "word_eval_boost",
            expr,
            [
                f"if f(x) = {poly}, what is f({xv})?",
                f"find the value of {poly} when x is {xv}",
                f"evaluate {poly},x={xv}",
            ],
        ))

    # 7. Targeted polish for the 8 remaining CAS/LinAlg patterns
    for k in (2, 3, 5, 6, 7):
        specs.append(("cas_diff_trig", f"diff sin({k}x)", [f"find derivative of sin({k}x)", f"differentiate sin({k}x)"]))
        specs.append(("cas_diff_trig", f"diff cos({k}x)", [f"find derivative of cos({k}x)", f"differentiate cos({k}x)"]))
    for k in (2, 3, 4, 5):
        specs.append(("cas_int_xcos", f"int x*cos({k}x)", [f"integrate x*cos({k}x)", f"find integral of x*cos({k}x)"]))
    specs.append(("cas_int_xcos", "int cos(x)*x", ["integrate cos(x)*x", "find integral of x*cos(x)"]))
    for a in (2, 3, 4, 5, 6, 7):
        specs.append(("cas_pf_polish", f"pf 1/(x^2-{a*a})", [f"partial fractions of 1/(x^2-{a*a})", f"pf 1/(x^2-{a*a})"]))
    for a, b in ((1, 2), (2, 5), (3, 4), (4, 3), (5, 2), (2, 7)):
        specs.append(("cas_expand_polish", f"expand (x+{a})*(x-{b})", [f"expand (x+{a})*(x-{b})", f"multiply out (x+{a})*(x-{b})"]))
    for mm in (500, 1000, 1500, 2500, 5000):
        specs.append(("cas_conv_polish", f"conv {mm} mm m", [f"convert {mm} mm m", f"convert {mm} mm to m"]))
    for v1, v2 in (("[1,2]", "[3,5]"), ("[2,3]", "[4,1]"), ("[5,1]", "[2,4]"), ("[3,4]", "[1,2]")):
        arg = f"[{v1}],[{v2}]"
        specs.append(("cas_dot_polish", f"dot {arg}", [f"dot product of {arg}", f"dot {arg}"]))

    return specs


def build_expr_specs(lib: ctypes.CDLL) -> list[tuple[str, str, str, list[str]]]:
    """Return (category, expr, result_str, prompts) for stage3_eval_calc_expression."""
    cases = [
        ("cas_numtheory_expr", "isprime 97", ["is 97 prime?", "isprime 97"]),
        ("cas_numtheory_expr", "isprime 91", ["is 91 prime?", "isprime 91"]),
        ("cas_numtheory_expr", "gcd(48, 18)", ["gcd of 48 and 18", "gcd(48, 18)"]),
        ("cas_numtheory_expr", "lcm(12, 18)", ["lcm of 12 and 18", "lcm(12, 18)"]),
    ]
    out: list[tuple[str, str, str, list[str]]] = []
    val = ctypes.c_int32(0)
    for cat, expr, prompts in cases:
        ok = lib.stage3_eval_calc_expression(expr.encode("ascii"), ctypes.byref(val))
        if not ok:
            raise ValueError(f"stage3_eval_calc_expression rejected: {expr!r}")
        out.append((cat, expr, str(val.value), prompts))
    return out


def build_multiturn_and_refusal_rows(lib: ctypes.CDLL, start_idx: int) -> list[dict]:
    """Build multi-turn ans follow-ups and refusal/ask rows for new CAS & linalg tools."""
    rows: list[dict] = []
    idx = start_idx

    def _eval(expr: str) -> str:
        buf = ctypes.create_string_buffer(88)
        if not lib.stage3_eval_calc_text(expr.encode("ascii"), buf, 88):
            raise ValueError(f"C eval failed for {expr!r}")
        return buf.value.decode("ascii")

    # Multi-turn ans chains across CAS/linalg
    chains = [
        ("determinant of [[1,2,3],[0,1,4],[5,6,0]]", "det [[1,2,3],[0,1,4],[5,6,0]]", "is that prime?", "isprime ans", "1"),
        ("determinant of [[4,1],[2,9]]", "det [[4,1],[2,9]]", "factor that result", "pfac ans", None),
        ("trace of [[12,1],[0,24]]", "trace [[12,1],[0,24]]", "factor that", "pfac ans", None),
        ("euler totient of 36", "phi 36", "prime factor that", "pfac ans", None),
    ]
    for p1, c1, p2, c2, override_r2 in chains:
        r1 = _eval(c1)
        if override_r2 is not None:
            r2 = override_r2
        else:
            r2 = _eval(c2.replace("ans", r1))
        rows.append({
            "id": f"train_calc2_ext-{idx:05d}",
            "split": "train_calc2_ext",
            "source": "generated_calc2_c",
            "category": "cas_ans_followup",
            "style": "normal",
            "turns": [
                {"role": "user", "text": p1},
                {"role": "bot", "text": f"<calc>{c1}</calc>{r1}"},
                {"role": "user", "text": p2},
                {"role": "bot", "text": f"<calc>{c2}</calc>{r2}"},
            ],
            "gold": {
                "behavior": "followup",
                "calls": [{"tool": c1.split()[0], "code": c1}, {"tool": c2.split()[0], "code": c2}],
                "result_text": r2,
                "path": "model",
            },
        })
        idx += 1

    # Refusal / clarification rows for out-of-scope CAS requests
    refusals = [
        ("find the determinant of this 7x7 matrix", "I can only compute matrix operations up to 6x6.", "refuse"),
        ("solve the PDE u_t = u_xx", "I cannot solve partial differential equations; I only handle 1st and 2nd order ODEs.", "refuse"),
        ("give me the closed form of int e^(-x^2)", "<calc>int e^(-x^2)</calc>non-elem: erf(x). It has no elementary antiderivative.", "tool_refuse"),
        ("invert the matrix [[1,2],[2,4]]", "<calc>inv [[1,2],[2,4]]</calc>singular. That matrix has determinant 0 and no inverse.", "tool_refuse"),
        ("diagonalize [[2,1],[0,2]]", "Do you want its eigenvalues first, or should I check eigenspace for lambda=2?", "ask"),
    ]
    for user_text, bot_text, behavior in refusals:
        rows.append({
            "id": f"train_calc2_ext-{idx:05d}",
            "split": "train_calc2_ext",
            "source": "generated_calc2_c",
            "category": "cas_scope_guard",
            "style": "normal",
            "turns": [
                {"role": "user", "text": user_text},
                {"role": "bot", "text": bot_text},
            ],
            "gold": {"behavior": behavior, "calls": [], "result_text": "", "path": "model"},
        })
        idx += 1

    # Post-<calc> multi-quantity answers & non-math chat negative controls
    for r in (3, 4, 5, 7, 8, 11, 12, 14):
        p = r * (r + 1)
        cmd = f"solve x^2+x-{p}=0"
        res = _eval(cmd)
        rows.append({
            "id": f"train_calc2_ext-{idx:05d}",
            "split": "train_calc2_ext",
            "source": "generated_calc2_c",
            "category": "word_consec_polish",
            "style": "normal",
            "turns": [
                {"role": "user", "text": f"the product of two consecutive positive integers is {p}. find both integers"},
                {"role": "bot", "text": f"<calc>{cmd}</calc>{res}. The two integers are {r} and {r + 1}."},
            ],
            "gold": {"behavior": "tool", "calls": [{"tool": "solve", "code": cmd}], "result_text": f"{r} and {r + 1}", "path": "model"},
        })
        idx += 1

    for r, k in ((10, 6), (12, 8), (14, 5), (17, 9), (20, 7), (25, 11)):
        s = 2 * r + k
        cmd = f"solve 2x+{k}={s}"
        res = _eval(cmd)
        rows.append({
            "id": f"train_calc2_ext-{idx:05d}",
            "split": "train_calc2_ext",
            "source": "generated_calc2_c",
            "category": "word_larger_polish",
            "style": "normal",
            "turns": [
                {"role": "user", "text": f"one number is {k} more than another and their sum is {s}. find the larger number"},
                {"role": "bot", "text": f"<calc>{cmd}</calc>{res}. The larger number is {r + k}."},
            ],
            "gold": {"behavior": "tool", "calls": [{"tool": "solve", "code": cmd}], "result_text": str(r + k), "path": "model"},
        })
        idx += 1

    chat_negatives = [
        ("can you search the internet for this?", "I am a calculator program, so I do not have internet access. I can help with math and science."),
        ("look this up online for me", "I am a calculator program, so I do not have internet access. I can help with math and science."),
        ("I walked 3 m yesterday and 2 in today", "That sounds like a nice walk. Let me know if you want me to convert or add any measurements."),
        ("my room is 4 m wide", "Got it. Let me know if you want to compute area, perimeter, or convert units."),
        ("hello, what can you help me with?", "I can solve equations, do calculus, linear algebra, unit conversions, and arithmetic."),
    ]
    for u_txt, b_txt in chat_negatives:
        rows.append({
            "id": f"train_calc2_ext-{idx:05d}",
            "split": "train_calc2_ext",
            "source": "generated_calc2_c",
            "category": "chat_neg_polish",
            "style": "normal",
            "turns": [{"role": "user", "text": u_txt}, {"role": "bot", "text": b_txt}],
            "gold": {"behavior": "chat", "calls": [], "result_text": "", "path": "model"},
        })
        idx += 1

    return rows

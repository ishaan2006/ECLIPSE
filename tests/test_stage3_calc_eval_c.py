"""tests/test_stage3_calc_eval_c.py - Verify C CAS symbolic/text evaluator."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = REPO_ROOT / "calc/infer_stage3_chat/src/stage3_calc_eval.c"
HDR_DIR = REPO_ROOT / "calc/infer_stage3_chat/src"
DYLIB_PATH = REPO_ROOT / "build/libstage3_calc_eval.dylib"


@pytest.fixture(scope="module")
def calc_eval_lib() -> ctypes.CDLL:
    if not SRC_PATH.exists():
        pytest.skip("stage3_calc_eval.c does not exist")
    DYLIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["clang", "-shared", "-fPIC", "-O2", f"-I{HDR_DIR}", str(SRC_PATH), str(HDR_DIR / "stage3_cas.c"),
         str(Path(__file__).with_name("stage3_math_layout_host.c")), "-o", str(DYLIB_PATH)],
        check=False,
        capture_output=True,
    )
    if res.returncode != 0:
        pytest.fail(f"Failed to compile stage3_calc_eval.c: {res.stderr.decode()}")
    lib = ctypes.CDLL(str(DYLIB_PATH))
    lib.stage3_eval_calc_text.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint8]
    lib.stage3_eval_calc_text.restype = ctypes.c_bool
    lib.stage3_eval_calc_expression.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32)]
    lib.stage3_eval_calc_expression.restype = ctypes.c_bool
    lib.layout_for_test.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.layout_for_test.restype = ctypes.c_int
    lib.indent_of_row_for_test.argtypes = [ctypes.c_int]
    lib.indent_of_row_for_test.restype = ctypes.c_int
    return lib


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("int 1/(x+3)", "ln|x+3|"),
        ("int 1/(x*(x^7+1))", "ln|x|-ln|x^7+1|/7"),
        ("int 1/(x(x^7+1))", "ln|x|-ln|x^7+1|/7"),
        ("int e^(-x^2),0,1", "0.746824"),
        ("lim (x^2-1)/(x-1),1", "2"),
        ("ode y'+3y=0", "y=C*e^(-3x)"),
        ("ode y''+4y=0", "y=A*cos(2x)+B*sin(2x)"),
        ("factor x^3-6x^2+11x-6", "(x-1)(x-2)(x-3)"),
        ("det [[1,2,3],[0,1,4],[5,6,0]]", "1"),
        ("eig [[2,1],[1,2]]", "3, 1"),
        ("trig sin(pi/3)", "sqrt(3)/2 (0.866025)"),
        ("trig cos(45)", "sqrt(2)/2 (0.707107)"),
        ("trig tan(pi/2)", "undefined"),
        ("diff ln(x)", "1/x"),
        ("diff e^(x^2)*cos(x)", "2x*e^(x^2)*cos(x)-e^(x^2)*sin(x)"),
        ("diff sin(x^2)/(1+x)", "2x*cos(x^2)/(x+1)-sin(x^2)/(x+1)^2"),
        ("diff 2^x", "2^x*ln(2)"),
        ("diff sqrt(x^2+1)", "x/sqrt(x^2+1)"),
        ("int x^2*sin(x)", "-x^2*cos(x)+2x*sin(x)+2cos(x)"),
        ("int cos(2x)*x", "x*sin(2x)/2+cos(2x)/4"),
        ("int x*e^(-2x)", "-x*e^(-2x)/2-e^(-2x)/4"),
        ("solve x^2=2", "x=+-sqrt(2)"),
        ("solve x^2+1=0", "x=+-i"),
        ("solve 2x^2+x=1", "x=-1, 1/2"),
        ("solve x^2-4x+4=0", "x=2"),
        ("solve 2x=1", "x=1/2"),
        ("solve -2x<1", "x>-1/2"),
        ("solve 0=1;0=0", "no solution"),
        ("solve 2x+y=1;x-y=0", "x=1/3, y=1/3"),
        ("ode y'+3y=2", "y=C*e^(-3x)+2/3"),
        ("ode y'-2y=e^(2x)", "y=C*e^(2x)+x*e^(2x)"),
        ("ode y'+2y=e^x", "y=C*e^(-2x)+e^x/3"),
        ("det [[0,1,0,0],[1,0,0,0],[0,0,3,0],[0,0,0,2]]", "-6"),
        ("det [[999999,0],[0,999999]]", "999998000001"),
        ("det [[1,0,0,0,0],[0,2,0,0,0],[0,0,3,0,0],[0,0,0,4,0],[0,0,0,0,5]]", "120"),
        ("rref [[0,2,4],[1,3,7]]", "[[1,0,1],[0,1,2]]"),
        ("rank [[1,2,3],[2,4,6]]", "1"),
        ("rref [[1/2,1],[0,0]]", "[[1,2],[0,0]]"),
        ("inv [[2,0,0],[0,3,0],[0,0,1/2]]", "[[1/2,0,0],[0,1/3,0],[0,0,2]]"),
        ("linsolve [[2,1,1],[1,-1,0]]", "[[1/3],[1/3]]"),
        ("linsolve [[1,1,1],[2,2,3]]", "no solution"),
        ("null [[1,2,3]]", "[[-2,1,0],[-3,0,1]]"),
        ("null [[1,0],[0,1]]", "[]"),
        ("linsolve [[1,2,3],[2,4,6]]", "free vars; rref [[1,2,3],[0,0,0]]"),
        ("rowspace [[1,2,3],[2,4,6]]", "[[1,2,3]]"),
        ("colspace [[1,2,0],[2,4,1]]", "[[1,0],[2,1]]"),
        ("eigenspace [[2,1],[1,2]],3", "[[1,1]]"),
        ("lsq [[1,1],[1,3],[1,4]]", "[[8/3]]"),
        ("trans [[1,2,3],[4,5,6]]", "[[1,4],[2,5],[3,6]]"),
        ("trace [[1/3,0],[2,1/6]]", "1/2"),
        ("madd [[1/3,-1]],[[1/6,3]]", "[[1/2,2]]"),
        ("msub [[1,4]],[[2,1/2]]", "[[-1,7/2]]"),
        ("mmul [[1,2],[3,4]],[[5],[6]]", "[[17],[39]]"),
        ("dot [[1,2]],[[3,4]]", "11"),
        ("cross [[1,0,0]],[[0,1,0]]", "[[0,0,1]]"),
        ("proj [[2,3]],[[1,1]]", "[[5/2,5/2]]"),
        ("proj [[2,3]],[[0,0]]", "zero direction"),
        ("norm [[1,1]]", "sqrt(2)"),
        ("norm [[3/2,2]]", "5/2"),
        ("charpoly [[1,0,0],[0,2,0],[0,0,3]]", "[[1,-6,11,-6]]"),
        ("det [[1/2,0],[0,2/3]]", "1/3"),
        ("eig [[0,-1],[1,0]]", "(0+-i*sqrt(4))/2"),
        ("eig [[1,2,0],[0,2,0],[0,0,3]]", "1, 2, 3"),
        ("eig [[0,0,6],[1,0,-11],[0,1,6]]", "1, 3, 2"),
        ("inv [[2,1],[1,2]]", "((2/3,-1/3),(-1/3,2/3))"),
        ("inv [[1,2],[2,4]]", "singular"),
        ("solve 2x+y=5; x-y=1", "x=2, y=1"),
        ("solve x+y+z=6; 2x-y+z=3; x+2y-z=2", "x=1, y=2, z=3"),
        ("solve x^3-6x^2+11x-6=0", "x=1, 2, 3"),
        ("expand (x+2)*(x-3)", "x^2-x-6"),
        ("expand (x+1)^3", "x^3+3x^2+3x+1"),
        ("at x^2+1,x=3", "10"),
        ("eval 2x+1,x=1/2", "2"),
        ("factor 2x^2+5x+2", "(x+2)(2x+1)"),
    ],
)
def test_stage3_eval_calc_text_cases(calc_eval_lib: ctypes.CDLL, expr: str, expected: str) -> None:
    out = ctypes.create_string_buffer(88)
    ok = calc_eval_lib.stage3_eval_calc_text(expr.encode("ascii"), out, 88)
    assert ok is True
    assert out.value.decode("ascii") == expected

    answer = expected.split(" -> ")[-1]
    text = "= " + answer
    rows = render_rows(calc_eval_lib, text)
    if "\t/" in rows:
        rendered = rows.replace("\n", "").replace("\t/", "/")
        for label in ("B", "A"):
            head, marker, definition = rendered.partition(f"{label} = ")
            if marker:
                rendered = head.replace(label, definition)
        assert rendered == answer
    else:
        assert rows.replace("\n", "") == text


def render_rows(lib: ctypes.CDLL, text: str) -> str:
    rows = ctypes.create_string_buffer(2048)
    assert lib.layout_for_test(text.encode("ascii"), rows, len(rows)) > 0
    return rows.value.decode("ascii")


def test_math_layout_fraction_matrix_and_units(calc_eval_lib: ctypes.CDLL) -> None:
    assert render_rows(calc_eval_lib, "= 1/3") == "1\t/\n3\n"
    assert render_rows(calc_eval_lib, "= [[1,0],[0,1]]") == "= [[1,0],\n[0,1]]\n"
    assert render_rows(calc_eval_lib, "= 98.08 g/mol") == "= 98.08 g/mol\n"
    term = "(" + "+".join(["x^2"] * 20) + ")"
    labeled = render_rows(calc_eval_lib, f"= {term}/sqrt2")
    assert labeled.replace("\n", "") == f"A\t/sqrt2A = {term}"
    for text in ("= " + "9" * 237, "solve x^2 + 1 = ERR", "factorial 13 = overflow"):
        assert render_rows(calc_eval_lib, text).replace("\n", "") == text


def test_math_layout_continuation_rows_hang_and_stay_in_bounds(calc_eval_lib: ctypes.CDLL) -> None:
    # Matrix rows align under the first inner bracket ("= [" is 24 px in the host font).
    render_rows(calc_eval_lib, "= [[1,0],[0,1]]")
    assert calc_eval_lib.indent_of_row_for_test(0) == 30
    assert calc_eval_lib.indent_of_row_for_test(1) == 30 + 24
    # Wrapped sums hang by 8 px and every row fits the screen.
    long_sum = "= " + "+".join(f"{n}x" for n in range(100, 140))
    rows = render_rows(calc_eval_lib, long_sum).splitlines()
    assert len(rows) > 1
    assert calc_eval_lib.indent_of_row_for_test(0) == 30
    assert all(calc_eval_lib.indent_of_row_for_test(i) == 38 for i in range(1, len(rows)))
    assert "".join(rows) == long_sum
    # Separate results break after the semicolon, not inside a matrix.
    qr = "= U=[[1,1/2],[1,-1/2]]; T=[[1,1/2],[0,1]]; d=[[2,1/2]]"
    rows = render_rows(calc_eval_lib, qr).splitlines()
    assert "".join(rows) == qr
    assert any(row.startswith("T=") for row in rows)
    # Stacked fractions keep both parts centred and unhung.
    render_rows(calc_eval_lib, "= (x+1)/(x^2+1)")
    assert calc_eval_lib.indent_of_row_for_test(1) >= 30


# Every CAS answer is computed (no lookup tables), so these are checked by meaning with SymPy rather than by
# spelling: an antiderivative must differentiate back to the integrand, a value must match SymPy's.
CAS_OUTPUT_TRANSFORMATIONS = None


def parse_cas_output_with_sympy(text: str):
    import sympy
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    global CAS_OUTPUT_TRANSFORMATIONS
    if CAS_OUTPUT_TRANSFORMATIONS is None:
        CAS_OUTPUT_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)
    text = text.split(" (")[0]  # drop the decimal approximation
    pieces = text.split("|")
    if len(pieces) % 2 == 0:
        raise ValueError(f"unbalanced |...| in {text!r}")
    text = "".join(piece if i % 2 == 0 else f"(Abs({piece}))" for i, piece in enumerate(pieces))
    names = {"x": sympy.Symbol("x", real=True), "e": sympy.E, "pi": sympy.pi, "ln": sympy.log, "atan": sympy.atan,
             "Abs": sympy.Abs, "sqrt": sympy.sqrt, "C": sympy.Symbol("C")}
    return parse_expr(text, local_dict=names, transformations=CAS_OUTPUT_TRANSFORMATIONS)


def run_cas_text(lib: ctypes.CDLL, text: str) -> str:
    out = ctypes.create_string_buffer(250)
    assert lib.stage3_eval_calc_text(text.encode("ascii"), out, len(out)), text
    return out.value.decode("ascii")


ANTIDERIVATIVE_CASES = [
    ("int 1/x", "1/x"),
    ("int 1 / (x^2 + 1)", "1/(x**2+1)"),
    ("int e^x*(1/x + ln(x))", "exp(x)*(1/x+log(x))"),
    ("int 1/ln(x) - 1/(ln(x))^2", "1/log(x)-1/log(x)**2"),
    ("int (x^2+1)/(x^4+1)", "(x**2+1)/(x**4+1)"),
    ("int (x^2-1)/(x^4+1)", "(x**2-1)/(x**4+1)"),
    ("int sin^3(x)/(sin^3(x)+cos^3(x))", "sin(x)**3/(sin(x)**3+cos(x)**3)"),
    ("int sqrt(tan(x))", "sqrt(tan(x))"),
    ("int 1/(x(x^7+1))", "1/(x*(x**7+1))"),
    ("int x^2*sin(x)", "x**2*sin(x)"),
    ("int x*e^(-2x)", "x*exp(-2*x)"),
]


@pytest.mark.parametrize(("command", "integrand"), ANTIDERIVATIVE_CASES)
def test_computed_antiderivative_differentiates_back(calc_eval_lib: ctypes.CDLL, command: str, integrand: str) -> None:
    import sympy

    answer = parse_cas_output_with_sympy(run_cas_text(calc_eval_lib, command))
    x = sympy.Symbol("x", real=True)
    difference = sympy.diff(answer, x) - sympy.sympify(integrand, locals={"x": x})
    for point in (0.3, 0.7, 1.0, 1.3):  # inside every case's domain (tan x > 0 for sqrt(tan x))
        assert abs(complex(difference.subs(x, point).evalf())) < 1e-9, (command, point)


VALUE_CASES = [  # command, exact SymPy value
    ("integrate sin x/x ,(inf)", "pi/2"),
    ("int sin(x)/x,0,inf", "pi/2"),
    ("int e^(-x^2),0,inf", "sqrt(pi)/2"),
    ("int exp(-x^2),(-inf),(inf)", "sqrt(pi)"),
    ("int 1/(x^2*(x+1)),1,2", "-2*log(2)+log(3)+1/2"),
    ("int ln(x),0,1", "-1"),
    ("int 1/sqrt(x),0,1", "2"),
    ("lim sin(x)/x,inf", "0"),
    ("lim sin(x)/x,0", "1"),
    ("lim (1+1/x)^x,inf", "E"),
    ("lim sqrt(x^2+x)-x,inf", "1/2"),
]


@pytest.mark.parametrize(("command", "value"), VALUE_CASES)
def test_computed_value_matches_sympy(calc_eval_lib: ctypes.CDLL, command: str, value: str) -> None:
    import sympy

    answer = parse_cas_output_with_sympy(run_cas_text(calc_eval_lib, command))
    assert sympy.simplify(answer - sympy.sympify(value)) == 0, command


EXPRESSION_CASES = [  # command, SymPy expression equal to the answer
    ("series sin(x),5", "x-x**3/6+x**5/120"),
    ("series e^x,3", "1+x+x**2/2+x**3/6"),
    ("series sin(x)/x,4", "1-x**2/6+x**4/120"),
    ("pf 1/(x^2-1)", "1/(x**2-1)"),
    ("pf 1/(x*(x^7+1))", "1/(x*(x**7+1))"),
    ("factor x^4+4", "x**4+4"),
    ("diff e^(x^2)*cos(x)", "diff(exp(x**2)*cos(x), x)"),
]


@pytest.mark.parametrize(("command", "expected"), EXPRESSION_CASES)
def test_computed_expression_matches_sympy(calc_eval_lib: ctypes.CDLL, command: str, expected: str) -> None:
    import sympy

    x = sympy.Symbol("x", real=True)
    answer = parse_cas_output_with_sympy(run_cas_text(calc_eval_lib, command))
    assert sympy.simplify(answer - sympy.sympify(expected, locals={"x": x})) == 0, command


@pytest.mark.parametrize("command", ["int e^(-x^2)", "int sin(x)/x", "int sqrt(1+x^3)"])
def test_non_elementary_integrals_are_reported(calc_eval_lib: ctypes.CDLL, command: str) -> None:
    assert run_cas_text(calc_eval_lib, command) == "no elementary antiderivative found"


def test_chained_commands_pass_the_exact_answer(calc_eval_lib: ctypes.CDLL) -> None:
    assert run_cas_text(calc_eval_lib, "diff x^3 & int ans") == "x^3"
    assert run_cas_text(calc_eval_lib, "solve 2x=6 & at x^2+1,x=ans") == "10"
    assert run_cas_text(calc_eval_lib, "int sin(x)/x,0,inf & at 2*ans") == "pi (3.14159)"


def test_step_prefix_names_the_rule(calc_eval_lib: ctypes.CDLL) -> None:
    assert run_cas_text(calc_eval_lib, "step int x*e^x") == "parts u=x -> x*e^x-e^x"


def test_stage3_eval_calc_ans_recall(calc_eval_lib: ctypes.CDLL) -> None:
    out = ctypes.create_string_buffer(88)
    val = ctypes.c_int32(0)
    assert calc_eval_lib.stage3_eval_calc_expression(b"12", ctypes.byref(val)) is True
    assert val.value == 12
    assert calc_eval_lib.stage3_eval_calc_text(b"factor x^2-ans*x+35", out, 88) is True
    assert out.value.decode("ascii") == "(x-5)(x-7)"
    assert calc_eval_lib.stage3_eval_calc_text(b"det [[1,2,3],[0,1,4],[5,6,0]]", out, 88) is True
    assert out.value.decode("ascii") == "1"
    assert calc_eval_lib.stage3_eval_calc_expression(b"ans + 41", ctypes.byref(val)) is True
    assert val.value == 42
    assert calc_eval_lib.stage3_eval_calc_text(b"int sin(x)/x,0,1", out, 88) is True
    assert abs(float(out.value.decode("ascii")) - 0.9461) < 0.001
    assert calc_eval_lib.stage3_eval_calc_text(b"int sqrt(1+x^3),0,1", out, 88) is True
    assert abs(float(out.value.decode("ascii")) - 1.1114) < 0.001


@pytest.mark.parametrize("expr", ["diff sin(x", "diff 2*", "inv [[1,2],[3,4],", "det [[1,2],[3]]"])
def test_stage3_eval_rejects_malformed_symbolic_input(calc_eval_lib: ctypes.CDLL, expr: str) -> None:
    out = ctypes.create_string_buffer(88)
    assert not calc_eval_lib.stage3_eval_calc_text(expr.encode("ascii"), out, len(out))

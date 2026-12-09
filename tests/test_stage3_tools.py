"""[host-int] Stage 3 v1 tools: calc, solve, expand, factor, dispatch, typed-math detector, golden vectors.

Expected values in the hand tables were worked out by hand, not copied from the implementation. The golden-vector
test also checks every random case against an independent expectation (plain Fraction arithmetic, the roots the
polynomial was built from, or the planted solution of a system).
"""
import json
from fractions import Fraction
from pathlib import Path

import pytest

from reference.stage3_tool_math import ToolError, format_number, parse_expression, square_root
from reference.stage3_tools import detect_typed_math, run_tool_span, split_tool_span
from tools.build_stage3_tool_vectors import build_vectors

VECTORS_PATH = Path(__file__).resolve().parents[1] / "golden/stage3_tools/vectors.json"


@pytest.mark.parametrize(("span", "text"), [
    ("3/4+1/6", "11/12"),
    ("2^10", "1024"),
    ("2^-2", "0.25"),
    ("-2^2", "-4"),
    ("(-2)^2", "4"),
    ("2^3^2", "512"),
    ("sqrt(16)", "4"),
    ("sqrt(1/4)", "0.5"),
    ("7/2", "3.5"),
    ("1/3", "1/3"),
    ("10%3", "1"),
    ("-7%3", "-1"),
    ("gcd(12,18)", "6"),
    ("lcm(4,6)", "12"),
    ("round(2.345,2)", "2.35"),
    ("round(-2.5)", "-3"),
    ("0.15*80", "12"),
    ("2(3+4)", "14"),
    ("96/12", "8"),
    ("abs(-3.5)", "3.5"),
])
def test_calc_exact(span, text):
    result = run_tool_span(span)
    assert (result.tool, result.code, result.injected_text, result.approx) == ("calc", "OK", text, False)


@pytest.mark.parametrize(("span", "text"), [
    ("sqrt(2)", "1.414214"),        # 1.41421356...
    ("sqrt(1000)", "31.622777"),    # 31.6227766...
    ("pi*3^2", "28.274334"),        # 28.2743338...
    ("504/1481", "0.340311"),       # denominator above 100 is shown rounded
])
def test_calc_approximate(span, text):
    result = run_tool_span(span)
    assert (result.code, result.injected_text, result.approx) == ("OK", text, True)


@pytest.mark.parametrize(("span", "code", "injected"), [
    ("1/0", "ERR", "ERR zero"), ("0^0", "ERR", "ERR zero"), ("0^-1", "ERR", "ERR zero"), ("sqrt(-1)", "ERR", "ERR root"),
    ("50000^2", "ERR", "ERR range"), ("1234567890", "ERR", "ERR range"), ("1.1234567", "ERR", "ERR range"),
    ("gcd(1.5,3)", "ERR", "ERR whole"), ("2^0.5", "UNSUPPORTED", "no exponent"), ("x+1", "UNSUPPORTED", "no variables"),
    ("2^65", "UNSUPPORTED", "no range"), ("3 4", "SYNTAX", "ERR syntax"), ("", "SYNTAX", "ERR syntax"),
    ("3=4", "SYNTAX", "ERR syntax"), ("calculate 3+4", "SYNTAX", "ERR syntax"), ("sqrt(1,2)", "SYNTAX", "ERR syntax"),
    ("sin(30)", "UNSUPPORTED", "no trig"), ("ln(2)", "UNSUPPORTED", "no log"),
])
def test_calc_errors(span, code, injected):
    result = run_tool_span(span)
    assert result.code == code
    assert result.injected_text == injected


@pytest.mark.parametrize(("span", "text"), [
    ("expand (x+2)*(x-3)", "x^2-x-6"),
    ("expand (x+1)^2", "x^2+2x+1"),
    ("expand (2x-1)(x+3)", "2x^2+5x-3"),
    ("expand (x+y)^2", "x^2+2xy+y^2"),
    ("expand x/2+x/3", "(5/6)x"),
    ("expand (x-1)(x+1)", "x^2-1"),
    ("expand x-x", "0"),
    ("expand 2x(3x-4)", "6x^2-8x"),
    ("expand (x^2+1)(x^2-1)", "x^4-1"),
])
def test_expand(span, text):
    result = run_tool_span(span)
    assert (result.tool, result.code, result.injected_text) == ("expand", "OK", text)


@pytest.mark.parametrize(("span", "code"), [("expand (x+1)^5", "UNSUPPORTED"), ("expand 1/x", "UNSUPPORTED")])
def test_expand_limits(span, code):
    assert run_tool_span(span).code == code


@pytest.mark.parametrize(("span", "text"), [
    ("factor x^2-5x+6", "(x-2)(x-3)"),
    ("factor 2x^2+5x-3", "(x+3)(2x-1)"),
    ("factor x^2-9", "(x+3)(x-3)"),
    ("factor x^2+1", "x^2+1"),
    ("factor x^4+5x^2+4", "(x^2+1)(x^2+4)"),
    ("factor x^4+4", "(x^2-2x+2)(x^2+2x+2)"),
    ("factor x^3-x", "x(x+1)(x-1)"),
    ("factor x^2-6x+9", "(x-3)^2"),
    ("factor 2x^2-8", "2(x+2)(x-2)"),
    ("factor -x^2+1", "-(x+1)(x-1)"),
    ("factor x^2/2-1/2", "(1/2)(x+1)(x-1)"),
    ("factor x^4-1", "(x+1)(x-1)(x^2+1)"),
    ("factor 4x^2-4x+1", "(2x-1)^2"),
    ("factor x^3+1", "(x+1)(x^2-x+1)"),
    ("factor 3x", "3x"),
    ("factor 12", "2^2*3"),
    ("factor -12", "-2^2*3"),
    ("factor 7", "7"),
])
def test_factor(span, text):
    result = run_tool_span(span)
    assert (result.tool, result.code, result.injected_text) == ("factor", "OK", text)


@pytest.mark.parametrize("span", ["factor x*y", "factor 1/2", "factor sqrt(2)x"])
def test_factor_unsupported(span):
    assert run_tool_span(span).code == "UNSUPPORTED"


@pytest.mark.parametrize(("span", "text", "approx"), [
    ("solve 2*x+5=17", "x=6", False),
    ("solve x*(x+3)=40", "x=-8 or x=5", False),
    ("solve x^2-5x+6=0", "x=2 or x=3", False),
    ("solve x^2-4", "x=-2 or x=2", False),
    ("solve (x-1)^2=0", "x=1", False),
    ("solve x^3-6x^2+11x-6=0", "x=1 or x=2 or x=3", False),
    ("solve x^4-5x^2+4=0", "x=-2 or x=-1 or x=1 or x=2", False),
    ("solve 3x/4=6", "x=8", False),
    ("solve 0.5*x+1.25=3", "x=3.5", False),
    ("solve 3x=1", "x=1/3", False),
    ("solve x^2=2", "x=-1.414214 or x=1.414214", True),
    ("solve x^2-5x+3=0", "x=0.697224 or x=4.302776", True),   # (5 -+ sqrt(13))/2 = 0.6972243..., 4.3027756...
    ("solve x^2-2x-1=0", "x=-0.414214 or x=2.414214", True),  # 1 -+ sqrt(2)
    ("solve x^4-4=0", "x=-1.414214 or x=1.414214", True),
    ("solve x^2+1=0", "no real solution", False),
    ("solve x^4+4=0", "no real solution", False),
    ("solve x=x", "every x", False),
    ("solve x+1=x", "no solution", False),
    ("solve 2+2=4", "true", False),
    ("solve 2+2=5", "false", False),
    ("solve x+y=30;x-y=4", "x=17, y=13", False),
    ("solve x+y+z=6;2x-y+z=3;x+2y-z=2", "x=1, y=2, z=3", False),
    ("solve x+y=1;x+y=2", "no solution", False),
    ("solve x+y=1;2x+2y=2", "infinitely many solutions", False),
    ("solve x+y=3;x-y=1;2x+y=5", "x=2, y=1", False),
    ("solve a+b=3;a-b=1", "a=2, b=1", False),
    ("solve 2*x=pi", "x=1.570796", True),
])
def test_solve(span, text, approx):
    result = run_tool_span(span)
    assert (result.tool, result.code, result.injected_text, result.approx) == ("solve", "OK", text, approx)


@pytest.mark.parametrize(("span", "code"), [
    ("solve x^3-2=0", "UNSUPPORTED"), ("solve 2x+3y=6", "UNSUPPORTED"), ("solve x^2+y=1;x+y=1", "UNSUPPORTED"),
    ("solve 1/x=2", "UNSUPPORTED"), ("solve x/0=1", "ERR"), ("solve x=1=2", "SYNTAX"),
    ("solve x+y=1;x-y", "SYNTAX"), ("expand x=1", "SYNTAX"),
])
def test_solve_errors(span, code):
    assert run_tool_span(span).code == code


@pytest.mark.parametrize(("span", "forms"), [
    ("solve x^2-5x+3=0", {"(5-sqrt(13))/2", "(5+sqrt(13))/2"}),
    ("solve x^2-2x-1=0", {"1-sqrt(2)", "1+sqrt(2)"}),
    ("solve x^2=2", {"-sqrt(2)", "sqrt(2)"}),
    ("solve 2x^2=3", {"-sqrt(6)/2", "sqrt(6)/2"}),
])
def test_solve_exact_forms_in_detail(span, forms):
    assert set(run_tool_span(span).detail["exact_forms"].values()) == forms


def test_dispatch_keywords():
    assert split_tool_span("solve 2*x+5=17") == ("solve", "2*x+5=17")
    assert split_tool_span(" expand (x+1)^2") == ("expand", "(x+1)^2")
    assert split_tool_span("factor(x^2-1)") == ("factor", "(x^2-1)")
    assert split_tool_span("3+4") == ("calc", "3+4")
    assert split_tool_span("solver") == ("calc", "solver")


def test_parser_precedence_and_implicit_multiplication():
    assert parse_expression("1/2x").polynomial == parse_expression("(1/2)*x").polynomial
    assert parse_expression("2x^2").polynomial == parse_expression("2*(x^2)").polynomial
    assert parse_expression("(x+1)(x-1)").polynomial == parse_expression("x^2-1").polynomial
    assert parse_expression("xy").polynomial == parse_expression("x*y").polynomial
    assert parse_expression("x - x").variables == ["x"]
    with pytest.raises(ToolError) as error:
        parse_expression("x2")
    assert error.value.code == "SYNTAX"
    with pytest.raises(ToolError) as error:
        parse_expression("the number")
    assert error.value.code == "SYNTAX"


def test_square_root_rounding_is_exact():
    value, approx = square_root(Fraction(2))
    assert approx and value == Fraction(1414213562, 10 ** 9)  # sqrt(2) = 1.41421356237...
    # 10^9 * sqrt(0.0002) = 14142135.6237..., so 9 places give 0.014142136
    assert square_root(Fraction(2, 10000))[0] == Fraction(14142136, 10 ** 9)
    # values too large for 9 places at 32 bits fall back to fewer places
    big, _ = square_root(Fraction(10 ** 9 + 7))
    assert big == Fraction(316227767, 10000)  # 31622.7767...


@pytest.mark.parametrize(("span", "text", "approx"), [
    # a decimal in the input means decimal output
    ("70/1.75^2", "22.857143", True),           # exactly 160/7
    ("2/3", "2/3", False),                      # whole-number input keeps the fraction
    ("2/3.0", "0.666667", True),
    ("solve 1.5x=1", "x=0.666667", True),
    ("solve 3x=1", "x=1/3", False),
    ("expand x/3+0.5", "0.333333x+0.5", True),
    ("expand x/3", "(1/3)x", False),
    # overflow fallback: exact fractions too big for 32 bits become rounded decimals, flagged approximate
    ("1000*1.05^14", "1979.9316", True),        # 1979.93159944...; 8 significant digits
    ("1000*1.05^15", "2078.9282", True),        # 2078.92817941...
    ("1000*(1+0.05/12)^60", "1283.3587", True),  # 1283.35867850...
    ("1.05^64", "22.704667", True),             # 22.7046669...
    ("sqrt(2)*sqrt(2)", "2", True),
    ("0.1^20", "0", True),                      # below 0.5e-9 rounds to 0
])
def test_decimal_preference_and_overflow_fallback(span, text, approx):
    result = run_tool_span(span)
    assert (result.code, result.injected_text, result.approx) == ("OK", text, approx)


@pytest.mark.parametrize("span", ["50000^2", "2^31", "99999.999999*99999"])
def test_magnitude_above_32_bits_is_still_err(span):
    assert run_tool_span(span).code == "ERR"


def test_format_number_rules():
    assert format_number(Fraction(5, 2)) == "2.5"
    assert format_number(Fraction(1, 3)) == "1/3"
    assert format_number(Fraction(-7, 100)) == "-0.07"
    assert format_number(Fraction(1, 128)) == "0.007813"  # 7 places: rounded
    assert format_number(Fraction(126, 37)) == "126/37"


@pytest.mark.parametrize(("prompt", "tool", "argument"), [
    ("solve x^2-5x+6=0", "solve", "x^2-5x+6=0"),
    ("what is 3 + 4?", "calc", "3 + 4"),
    ("(x+2)(x-3)", "expand", "(x+2)(x-3)"),
    ("2x+5=17", "solve", "2x+5=17"),
    ("factor x^2-1", "factor", "x^2-1"),
    ("what is (x+1)^9", "expand", "(x+1)^9"),
    ("simplify 2*3+1", "calc", "2*3+1"),
    ("simplify (x+1)(x+2)", "expand", "(x+1)(x+2)"),
    ("Solve for x: 3x−4=11", "solve", "3x-4=11"),
    ("calculate 12 × 3 ÷ 4", "calc", "12 * 3 / 4"),
    ("x² - 4 = 0", "solve", "x^2 - 4 = 0"),
    ("what is 1/0", "calc", "1/0"),
])
def test_typed_math_detected(prompt, tool, argument):
    detected = detect_typed_math(prompt)
    assert detected is not None and (detected.tool, detected.argument) == (tool, argument)


@pytest.mark.parametrize("prompt", [
    "a number doubled plus 5 is 17", "3", "x", "is 5 - 3 ok", "what is x", "",
    "expand x=1",
])
def test_typed_math_not_detected(prompt):
    assert detect_typed_math(prompt) is None


def _evaluate(coefficients, x):
    total = Fraction(0)
    for coefficient in reversed(coefficients):
        total = total * x + coefficient
    return total


def test_golden_vectors_are_current():
    assert json.loads(VECTORS_PATH.read_text(encoding="utf-8")) == json.loads(json.dumps(build_vectors()))


def test_golden_random_cases_match_independent_expectations():
    cases = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))["cases"]
    checked = 0
    for case in cases:
        span = case["span"]
        if "expected_value" in case:
            result = run_tool_span(span)
            if case["expected_value"] is None:
                assert result.code == "ERR", span
                checked += 1
                continue
            expected = Fraction(case["expected_value"])
            if result.code == "OK":
                exact_text = format_number(expected, prefer_decimal="." in span)
                if result.injected_text != exact_text:
                    # an overflow fallback rounded an intermediate value: the shown value must still be close
                    assert result.approx, span
                    shown = Fraction(result.injected_text)
                    places = len(result.injected_text.partition(".")[2])
                    tolerance = Fraction(1, 2 * 10 ** places) + abs(expected) * Fraction(1, 10 ** 7)
                    assert abs(shown - expected) <= tolerance, span
            else:
                assert result.code == "ERR" and abs(expected) > 2 ** 31 - 1, span  # only true magnitude overflow
            checked += 1
        elif "expected_roots" in case and span.startswith("solve"):
            result = run_tool_span(span)
            assert result.code == "OK", span
            roots = sorted({Fraction(root) for root in case["expected_roots"]})
            assert result.injected_text == " or ".join(f"x={format_number(root)}" for root in roots), span
            checked += 1
        elif "expected_roots" in case:  # factor: the factored text must expand back to the input
            result = run_tool_span(span)
            assert result.code == "OK", span
            original = parse_expression(span[len("factor "):]).polynomial
            assert parse_expression(result.injected_text).polynomial == original, span
            checked += 1
        elif "quadratic" in case:  # approximate roots must bracket a sign change within 1e-6
            a, b, c = case["quadratic"]
            result = run_tool_span(span)
            assert result.code == "OK", span
            if result.injected_text == "no real solution":
                assert b * b - 4 * a * c < 0, span
            else:
                for piece in result.injected_text.split(" or "):
                    root = Fraction(piece.split("=")[1])
                    step = Fraction(1, 10 ** 6)
                    if result.approx:
                        low, high = _evaluate([c, b, a], root - step), _evaluate([c, b, a], root + step)
                        assert low * high < 0, span
                    else:
                        assert _evaluate([c, b, a], root) == 0, span
            checked += 1
        elif "expected_solution" in case:
            result = run_tool_span(span)
            if result.injected_text not in ("no solution", "infinitely many solutions"):
                expected = ", ".join(f"{k}={format_number(Fraction(v))}" for k, v in case["expected_solution"].items())
                assert result.injected_text == expected, span
            checked += 1
    assert checked >= 300


# ---- typed-math detector, merged from experiment S3-TM01 plus two gaps found on the locked test set --------------------

import pytest as _pytest

from reference.stage3_tools import detect_typed_math as _detect


@_pytest.mark.parametrize("text,tool,argument", [
    ("15% of 80", "calc", "15/100*80"),
    ("what is 15 percent of 80", "calc", "15/100*80"),
    ("square root of 144", "calc", "sqrt(144)"),
    ("351 plus 905", "calc", "351 + 905"),
    ("what is 265 minus 222", "calc", "265 - 222"),
    ("194 divided by 21", "calc", "194 / 21"),
    ("can you work out 610 plus 176", "calc", "610 + 176"),
    ("can you solve 2x+5=17", "solve", "2x+5=17"),
    ("could you please solve 2x+5=17", "solve", "2x+5=17"),
    ("what is x if 4x-8=64", "solve", "4x-8=64"),
    ("solve 2x+y=7, x-y=2", "solve", "2x+y=7; x-y=2"),
    ("solve x+y=30 and x-y=4", "solve", "x+y=30; x-y=4"),
    ("factor x^2-4x-21 completely", "factor", "x^2-4x-21"),
    ("can you expand (x-4)(x-6)", "expand", "(x-4)(x-6)"),
    ("work out 6 × 7", "calc", "6 * 7"),
])
def test_typed_math_forms_recognized(text, tool, argument):
    found = _detect(text)
    assert found is not None and (found.tool, found.argument) == (tool, argument)


@_pytest.mark.parametrize("text", [
    "2026-11-17", "11/17/2026", "480-555-1234", "the game is over", "see you three times", "i have plus size shirts",
    "what is the time", "what is x", "what is x if", "hi, can you solve 2x+5=17", "hello", "what can you do",
    "i have 3 apples", "my team has 12 players", "tell me about the moon over the sea", "minus", "plus", "divided by",
    "square root of", "percent of", "what is the capital of peru", "who wrote hamlet",
])
def test_typed_math_not_recognized(text):
    assert _detect(text) is None


def test_date_is_not_subtraction():
    assert _detect("2026-11-17") is None and _detect("what is 2026-11-17") is None


# ---- integrate (added to scope 2026-11-17) --------------------------------------------------------------------------

@_pytest.mark.parametrize("span,text", [
    ("integrate x^3", "0.25x^4+C"), ("integrate 3*x^2+2*x+5", "x^3+x^2+5x+C"), ("integrate x^2/3", "(1/9)x^3+C"),
    ("integrate 5", "5x+C"), ("integrate 0", "C"), ("integrate y^2", "(1/3)y^3+C"),
    ("integrate x^2,0,3", "9"), ("integrate 2*x,1,4", "15"), ("integrate x^2,3,0", "-9"), ("integrate x^2,1,1", "0"),
    ("integrate 0.5*x,0,3", "2.25"), ("integrate x^2,0,1", "1/3"),
])
def test_integrate_results(span, text):
    from reference.stage3_tools import run_tool_span
    result = run_tool_span(span)
    assert result.code == "OK" and result.injected_text == text


@_pytest.mark.parametrize("span,code", [
    ("integrate x*y", "UNSUPPORTED"), ("integrate x^5", "UNSUPPORTED"), ("integrate sqrt(x)", "UNSUPPORTED"),
    ("integrate 1/x", "UNSUPPORTED"), ("integrate x^2,0,x", "UNSUPPORTED"), ("integrate x^2,1", "SYNTAX"),
    ("integrate x^2,0,1,2", "SYNTAX"), ("integrate sin(x)", "UNSUPPORTED"),
])
def test_integrate_out_of_scope(span, code):
    from reference.stage3_tools import run_tool_span
    assert run_tool_span(span).code == code


@_pytest.mark.parametrize("text,argument", [
    ("integrate x^2", "x^2"), ("what is the integral of 3x^2+2", "3x^2+2"), ("find the integral of x^3 dx", "x^3"),
    ("integrate x^2 from 0 to 3", "x^2,0,3"), ("find the area under y=2x from 0 to 4", "2x,0,4"),
    ("can you integrate x^2 from 1 to 2", "x^2,1,2"), ("can you find the antiderivative of x^2+1", "x^2+1"),
])
def test_integrate_typed_forms(text, argument):
    found = _detect(text)
    assert found is not None and (found.tool, found.argument) == ("integrate", argument)


@_pytest.mark.parametrize("text", ["what is the integral of cos x", "integral", "i love integrals", "integrate"])
def test_integrate_typed_not_recognized(text):
    found = _detect(text)
    assert found is None or run_checked(found) != "OK"


def run_checked(found):
    from reference.stage3_tools import run_tool
    return run_tool(found.tool, found.argument).code


# ---- convert, evaluate, ans, reason tags, canonical calls (added 2026-11-18) ------------------------------------------

from reference.stage3_tools import canonical_call, typed_call
from reference.stage3_tools import run_tool_span as _run


@_pytest.mark.parametrize("span,text", [
    ("conv 96 in ft", "8 ft"), ("conv 5 ft in", "60 in"), ("conv 100 f c", "37.777778 c"), ("conv 0 c f", "32 f"),
    ("conv 300 k c", "26.85 c"), ("conv 1 mi km", "1.609344 km"), ("conv 2 lb oz", "32 oz"), ("conv 1 gal qt", "4 qt"),
    ("conv 60 mph kph", "96.56064 kph"), ("conv 50 kg lb", "110.23113 lb"), ("conv -40 f c", "-40 c"), ("conv 1/3 ft in", "4 in"),
    ("convert 96 in ft", "8 ft"),
])
def test_convert(span, text):
    result = _run(span)
    assert result.code == "OK" and result.injected_text == text


@_pytest.mark.parametrize("span,injected", [
    ("conv 5 kg ft", "ERR units"), ("conv 5 xx ft", "ERR unit"), ("conv 5 in", "ERR syntax"), ("conv x in ft", "no variables"),
])
def test_convert_errors(span, injected):
    assert _run(span).injected_text == injected


@_pytest.mark.parametrize("span,text", [
    ("at x^2+1,x=3", "10"), ("at 2x+3y,x=1,y=2", "8"), ("at x/3,x=1", "1/3"), ("at x^2,x=0.5", "0.25"), ("at 5,x=1", "5"),
    ("at (x+1)(x-1),x=1/2", "-0.75"), ("at x^2+1,x=-2", "5"), ("eval x^2,x=4", "16"),
])
def test_evaluate(span, text):
    result = _run(span)
    assert result.code == "OK" and result.injected_text == text


@_pytest.mark.parametrize("span,injected", [
    ("at x^2+y,x=2", "ERR values"), ("at x,x=y", "no values"), ("at x^2+1", "ERR syntax"),
])
def test_evaluate_errors(span, injected):
    assert _run(span).injected_text == injected


def test_ans_refers_to_the_previous_result():
    assert _run("ans/2", _run("365+101")).injected_text == "233"
    assert _run("3ans+1", _run("solve 2x+5=17")).injected_text == "19"
    assert _run("conv ans ft m", _run("20")).injected_text == "6.096 m"
    assert _run("ans+ans", _run("int x^2,0,3")).injected_text == "18"
    assert _run("ans*3", _run("1/3")).injected_text == "1"


@_pytest.mark.parametrize("earlier", ["solve x^2=9", "expand (x+1)^2", "1/0", "fac x^2-5x+6", None])
def test_ans_needs_a_single_number(earlier):
    previous = _run(earlier) if earlier else None
    assert _run("ans+1", previous).injected_text == "ERR ans"


def test_ans_uses_the_displayed_value():
    assert _run("ans^2", _run("sqrt(2)")).injected_text == "2.000001"  # 1.414214 squared, as the user would compute it


@_pytest.mark.parametrize("span,injected", [
    ("sin(30)", "no trig"), ("ln(2)", "no log"), ("solve sin(x)=1", "no trig"), ("solve 2^x=32", "no exponent"),
    ("solve 1/x=2", "no denominator"), ("solve x*y=6;x+y=5", "no nonlinear"), ("solve x^5=2", "no degree"),
    ("solve x^3-x-1=0", "no irrational"), ("int x^5", "no degree"), ("int 1/x", "no denominator"), ("10/0", "ERR zero"),
    ("sqrt(-4)", "ERR root"), ("1000000*1000000", "ERR range"), ("2^70", "no range"), ("gcd(1.5,3)", "ERR whole"),
    ("solve abs(x-3)=5", "no abs"), ("solve sqrt(x+5)=3", "no radical"),
])
def test_reason_tags(span, injected):
    assert _run(span).injected_text == injected


@_pytest.mark.parametrize("call,canonical", [
    ("solve 2*x+5=17", "solve 2x+5=17"), ("factor x^2-5*x+6", "fac x^2-5x+6"), ("integrate 3*x^2+2*x,1,4", "int 3x^2+2x,1,4"),
    ("solve x*(x+3)=40", "solve x(x+3)=40"), ("expand (x+2)*(x-3)", "expand (x+2)(x-3)"), ("convert 96 in  ft", "conv 96 in ft"),
    ("eval x^2+1, x=3", "at x^2+1,x=3"), ("3*(4+5)", "3*(4+5)"), ("2*pi", "2*pi"), ("x/2*x", "x/2*x"),
    ("solve 2*x+y=7; x-y=2", "solve 2x+y=7;x-y=2"),
])
def test_canonical_call(call, canonical):
    assert canonical_call(call) == canonical
    assert _run(call).injected_text == _run(canonical).injected_text


@_pytest.mark.parametrize("text,call", [
    ("convert 96 inches to feet", "conv 96 in ft"), ("how many feet are in 96 inches", "conv 96 in ft"),
    ("100 degrees f to c", "conv 100 f c"), ("evaluate x^2+1 when x=3", "at x^2+1,x=3"), ("f(x)=x^2+1, find f(3)", "at x^2+1,x=3"),
    ("if x=4 what is 3x^2-2", "at 3x^2-2,x=4"), ("what is sin(30)", "sin(30)"), ("what is 15% of 80", "15/100*80"),
    ("factor x^2-5x+6", "fac x^2-5x+6"), ("integrate x^2 from 0 to 3", "int x^2,0,3"), ("solve 2x+5=17", "solve 2x+5=17"),
])
def test_typed_call_is_canonical(text, call):
    found = _detect(text)
    assert found is not None and typed_call(found) == call


@_pytest.mark.parametrize("text", ["i have 3 apples in 2 boxes", "my dog is 5 in a way", "what is x if", "convert", "how many feet"])
def test_convert_and_evaluate_do_not_grab_chat(text):
    assert _detect(text) is None

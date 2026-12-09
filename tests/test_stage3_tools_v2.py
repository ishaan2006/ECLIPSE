"""Unit tests for all 14 Tier 1–3 extended math tools in `reference/stage3_tools_v2.py`."""
from __future__ import annotations

from reference.stage3_tools_v2 import complex_eval_or_solve, run_tool_span_v2


def test_tier1_o01_derivatives():
    assert run_tool_span_v2("diff x^3+4*x").text == "3x^2+4"
    assert run_tool_span_v2("diff 5*x^4-2*x^2+7*x-9").text == "20x^3-4x+7"


def test_tier1_o08_high_degree_polynomials():
    assert run_tool_span_v2("expand (x+1)^5").text == "x^5+5x^4+10x^3+10x^2+5x+1"
    assert run_tool_span_v2("int x^5").text == "(1/6)x^6+C"
    assert run_tool_span_v2("fac x^6-9").text == "(x^3+3)(x^3-3)"


def test_tier1_o03_inequalities():
    assert run_tool_span_v2("solve 3*x+5>20").text == "x>5"
    assert run_tool_span_v2("solve -2*x+4<=10").text == "x>=-3"


def test_tier1_o04_absolute_value():
    assert run_tool_span_v2("solve |x-5|=3").text == "x=2 or x=8"
    assert run_tool_span_v2("solve abs(2*x+1)=7").text == "x=-4 or x=3"
    assert run_tool_span_v2("solve |x+2|=-1").text == "no real solution"


def test_tier1_o05_rational_equations():
    assert run_tool_span_v2("solve x/(x-2)=4").text == "x=8/3"
    assert run_tool_span_v2("solve 1/x+1/3=5").text == "x=3/14"


def test_tier1_o06_radical_equations():
    assert run_tool_span_v2("solve sqrt(x+4)=3").text == "x=5"
    assert run_tool_span_v2("solve sqrt(x)=4").text == "x=16"


def test_tier2_o09_irrational_cubic():
    res = run_tool_span_v2("solve x^3-2*x-5=0")
    assert res.code == "OK" and res.approx is True
    assert res.text == "x=2.094551"


def test_tier2_o14a_four_unknowns():
    res = run_tool_span_v2("solve a+b+c+d=10; a-b=2; c+d=4; a+c=7")
    assert res.code == "OK"
    assert res.text == "a=4, b=2, c=3, d=1"


def test_tier2_o12_statistics():
    assert run_tool_span_v2("mean 2, 4, 6, 8, 10").text == "6"
    assert run_tool_span_v2("var 2, 4, 6, 8, 10").text == "8"
    assert run_tool_span_v2("sd 2, 4, 6, 8, 10").text == "2.828427"
    assert run_tool_span_v2("linreg (1,3),(2,5),(3,7)").text == "y=2x+1"


def test_tier2_o11_complex_numbers():
    assert run_tool_span_v2("(2+3*i)*(1-i)").text == "5+i"
    assert complex_eval_or_solve("solve x^2+9=0").text == "x=-3i or x=3i"


def test_tier2_o13_matrices():
    assert run_tool_span_v2("det [[1,2],[3,4]]").text == "-2"
    assert run_tool_span_v2("matmul [[1,2],[3,4]],[[5,6],[7,8]]").text == "[[19,22],[43,50]]"
    assert run_tool_span_v2("inv [[1,2],[3,4]]").text == "[[-2,1],[1.5,-0.5]]"


def test_tier3_o14b_nonlinear_systems():
    assert run_tool_span_v2("solve x*y=12; x+y=7").text == "(x=3, y=4) or (x=4, y=3)"
    assert run_tool_span_v2("solve x^2+y^2=25; x+y=7").text == "(x=3, y=4) or (x=4, y=3)"


def test_tier3_o07_o10_trig_exp_log():
    assert run_tool_span_v2("sin(30)").text == "0.5"
    assert run_tool_span_v2("cos(60)").text == "0.5"
    assert run_tool_span_v2("log(2,16)").text == "4"
    assert run_tool_span_v2("solve 2^x=32").text == "x=5"
    assert run_tool_span_v2("solve ln(x)=2").text == "x=7.389056"
    assert run_tool_span_v2("solve sin(x)=0.5").text == "x=30"


def test_tier3_o02_elementary_integrals():
    assert run_tool_span_v2("int sin(3*x)").text == "-(1/3)cos(3x)+C"
    assert run_tool_span_v2("int 1/x,1,2").text == "0.693147"
    assert run_tool_span_v2("int sqrt(4*x)").text == "(2/3)sqrt(4x^3)+C"
    assert run_tool_span_v2("int e^(2*x)").text == "(1/2)e^(2x)+C"

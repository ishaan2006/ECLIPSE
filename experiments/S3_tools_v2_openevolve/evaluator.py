"""Evaluator for OpenEvolve optimization of `reference/stage3_tools_v2.py` (Tiers 1–3)."""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BENCHMARK_CASES: tuple[tuple[str, str], ...] = (
    # Tier 1.1: Derivatives (polynomial + elementary + linear combinations)
    ("diff x^3+4*x", "3x^2+4"),
    ("diff 5*x^4-2*x^2+7*x-9", "20x^3-4x+7"),
    ("diff 12", "0"),
    ("diff x^6-3*x^3+x", "6x^5-9x^2+1"),
    ("diff sin(3*x)", "3cos(3x)"),
    ("diff cos(2*x)", "-2sin(2x)"),
    ("diff e^(4*x)", "4e^(4x)"),
    ("diff ln(x)", "1/x"),
    # Tier 1.2: High-degree polynomials
    ("expand (x+1)^5", "x^5+5x^4+10x^3+10x^2+5x+1"),
    ("expand (x-1)^6", "x^6-6x^5+15x^4-20x^3+15x^2-6x+1"),
    ("int x^5", "(1/6)x^6+C"),
    ("int 7*x^6", "x^7+C"),
    ("fac x^6-9", "(x^3+3)(x^3-3)"),
    ("fac x^4-5*x^2+4", "(x+2)(x+1)(x-1)(x-2)"),
    ("fac x^6-1", "(x+1)(x-1)(x^2+x+1)(x^2-x+1)"),
    # Tier 1.3: Inequalities (including both sides and negative flips)
    ("solve 3*x+5>20", "x>5"),
    ("solve -2*x+4<=10", "x>=-3"),
    ("solve 5*x-7<3*x+9", "x<8"),
    ("solve 10-4*x>=2*x-8", "x<=3"),
    # Tier 1.4: Absolute-value equations (including linear isolation & two-sided)
    ("solve |x-5|=3", "x=2 or x=8"),
    ("solve abs(2*x+1)=7", "x=-4 or x=3"),
    ("solve |x+2|=-1", "no real solution"),
    ("solve 2*|x-3|+1=9", "x=-1 or x=7"),
    ("solve |2*x-1|=|x+4|", "x=-1 or x=5"),
    # Tier 1.5: Rational equations (including general sum of fractions & extraneous roots)
    ("solve x/(x-2)=4", "x=8/3"),
    ("solve 1/x+1/3=5", "x=3/14"),
    ("solve 1/x-1/(x+2)=1/4", "x=-4 or x=2"),
    ("solve (x+1)/(x-1)=(x+5)/(x+1)", "x=3"),
    ("solve x/(x-3)=3/(x-3)", "no solution"),
    # Tier 1.6: Radical equations (including isolated & two-radical & extraneous)
    ("solve sqrt(x+4)=3", "x=5"),
    ("solve sqrt(x)=4", "x=16"),
    ("solve sqrt(x+4)+2=5", "x=5"),
    ("solve 2*sqrt(x-1)=6", "x=10"),
    ("solve sqrt(2*x+3)=sqrt(x+7)", "x=4"),
    ("solve sqrt(x+5)=-2", "no real solution"),
    # Tier 2.7: Irrational cubics & higher-degree real roots
    ("solve x^3-2*x-5=0", "x=2.094551"),
    ("solve x^3-3*x-1=0", "x=-1.532089 or x=-0.347296 or x=1.879385"),
    ("solve x^5-x-1=0", "x=1.167304"),
    # Tier 2.8: 4+ variable linear systems
    ("solve a+b+c+d=10; a-b=2; c+d=4; a+c=7", "a=4, b=2, c=3, d=1"),
    ("solve w+x+y+z=14; w-x=1; y-z=1; 2*w+y=12", "w=4, x=3, y=4, z=3"),
    # Tier 2.9: Statistics
    ("mean 2, 4, 6, 8, 10", "6"),
    ("var 2, 4, 6, 8, 10", "8"),
    ("sd 2, 4, 6, 8, 10", "2.828427"),
    ("linreg (1,3),(2,5),(3,7)", "y=2x+1"),
    ("linreg (0,1),(2,5),(4,9)", "y=2x+1"),
    # Tier 2.10: Complex numbers
    ("(2+3*i)*(1-i)", "5+i"),
    ("(1+i)^4", "-4"),
    ("csolve x^2+9=0", "x=-3i or x=3i"),
    ("csolve x^2-2*x+5=0", "x=1-2i or x=1+2i"),
    # Tier 2.11: Matrices
    ("det [[1,2],[3,4]]", "-2"),
    ("det [[2,0,1],[1,3,2],[0,4,1]]", "-6"),
    ("matmul [[1,2],[3,4]],[[5,6],[7,8]]", "[[19,22],[43,50]]"),
    ("inv [[1,2],[3,4]]", "[[-2,1],[1.5,-0.5]]"),
    # Tier 3.12: Nonlinear 2x2 systems
    ("solve x*y=12; x+y=7", "(x=3, y=4) or (x=4, y=3)"),
    ("solve x^2+y^2=25; x+y=7", "(x=3, y=4) or (x=4, y=3)"),
    ("solve y=x^2; y=2*x+3", "(x=-1, y=1) or (x=3, y=9)"),
    # Tier 3.13: Trig, exponentials & logs
    ("sin(30)", "0.5"),
    ("cos(60)", "0.5"),
    ("tan(45)", "1"),
    ("log(2,16)", "4"),
    ("log(10,1000)", "3"),
    ("solve 2^x=32", "x=5"),
    ("solve 3^x=81", "x=4"),
    ("solve ln(x)=2", "x=7.389056"),
    ("solve sin(x)=0.5", "x=30"),
    ("solve cos(x)=0.5", "x=60"),
    # Tier 3.14: Elementary integrals (indefinite, definite, linear combinations)
    ("int sin(3*x)", "-(1/3)cos(3x)+C"),
    ("int cos(2*x)", "(1/2)sin(2x)+C"),
    ("int 1/x,1,2", "0.693147"),
    ("int sqrt(4*x)", "(2/3)sqrt(4x^3)+C"),
    ("int e^(2*x)", "(1/2)e^(2x)+C"),
    ("int 6*sin(3*x)", "-2cos(3x)+C"),
)


def evaluate(program_path: str) -> dict:
    spec = importlib.util.spec_from_file_location("candidate_v2", program_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    run_fn = mod.run_tool_span_v2

    # Accuracy pass
    passed = 0
    failures = []
    for call, expected in BENCHMARK_CASES:
        try:
            res = run_fn(call)
            got = res.injected_text if res.code != "OK" else res.text
            if got == expected:
                passed += 1
            else:
                failures.append((call, expected, got))
        except Exception as exc:  # noqa: BLE001
            failures.append((call, expected, f"EXC:{exc}"))

    # Timing pass (15 repetitions of full benchmark suite)
    reps = 15
    t0 = time.perf_counter()
    for _ in range(reps):
        for call, _ in BENCHMARK_CASES:
            try:
                run_fn(call)
            except Exception:  # noqa: BLE001
                pass
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    accuracy = passed / len(BENCHMARK_CASES)
    combined_score = accuracy * 100.0 + (1000.0 / max(1.0, elapsed_ms)) if accuracy == 1.0 else accuracy * 100.0
    return {
        "passed": passed,
        "total": len(BENCHMARK_CASES),
        "accuracy": round(accuracy, 4),
        "elapsed_ms_15reps": round(elapsed_ms, 2),
        "combined_score": round(combined_score, 3),
        "failures": failures[:8],
    }


if __name__ == "__main__":
    import json
    target = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "reference/stage3_tools_v2.py")
    print(json.dumps(evaluate(target), indent=2))

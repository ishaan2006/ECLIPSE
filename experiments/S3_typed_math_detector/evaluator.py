"""Evaluator for S3-TM01: Typed-math detector accuracy & zero false positives."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.stage3_tools import run_tool

# Must match existing tests/test_stage3_tools.py 100%
EXISTING_POSITIVE = [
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
]

EXISTING_NEGATIVE = [
    "how many feet in 96 inches",
    "a number doubled plus 5 is 17",
    "3",
    "x",
    "is 5 - 3 ok",
    "what is x",
    "",
    "expand x=1",
]

# Extended typed-math cases: (prompt, expected_tool, expected_result_text)
EXTENDED_POSITIVE = [
    ("15% of 80", "calc", "12"),
    ("what is 25% of 160?", "calc", "40"),
    ("solve x+y=30, x-y=4", "solve", "x=17, y=13"),
    ("solve x+y=30 and x-y=4", "solve", "x=17, y=13"),
    ("can you solve 2x+5=17?", "solve", "x=6"),
    ("could you calculate 3/4 + 1/6?", "calc", "11/12"),
    ("solve for z: 3z - 9 = 0", "solve", "z=3"),
    ("find x and y: x+y=10; x-y=2", "solve", "x=6, y=4"),
    ("what is 351 plus 905?", "calc", "1256"),
    ("what is 12 times 15?", "calc", "180"),
    ("100 divided by 4", "calc", "25"),
    ("what is 50 minus 18?", "calc", "32"),
    ("square root of 144", "calc", "12"),
    ("what is the square root of 81?", "calc", "9"),
    ("find the roots of x^2-5x+6=0", "solve", "x=2 or x=3"),
    ("factor completely: x^2 - 9", "factor", "(x+3)(x-3)"),
    ("please solve 4x-3=13", "solve", "x=4"),
    ("2^10", "calc", "1024"),
    ("gcd(24, 36)", "calc", "12"),
    ("lcm(12, 18)", "calc", "36"),
    ("15 percent of 80", "calc", "12"),
    ("can you please solve 2x+5=17?", "solve", "x=6"),
    ("solve: 3x-6=0", "solve", "x=2"),
    ("expand: (x+1)^2", "expand", "x^2+2x+1"),
    ("what is 5 over 8?", "calc", "0.625"),
]

# Extended negative cases: MUST return None
EXTENDED_NEGATIVE = [
    "2026-11-17",
    "today is 2026-11-17",
    "hi, I'm in grade 9",
    "I have 2 questions",
    "differentiate x^2",
    "integrate 3x+1",
    "if x=3 what is 2x+1",
    "two numbers add to 30 and differ by 4",
    "the length of a rectangle is 3 more than its width and area is 40",
    "what is the weather tomorrow",
    "thanks!",
    "hello",
    "what is 3/4 cup of flour in grams",
    "pages 12-15",
    "911-555-1234",
    "12/25/2026",
    "5-star review",
    "what is cube root of 27",
]


def evaluate(program_path: str | Path) -> dict:
    spec = importlib.util.spec_from_file_location("candidate_tm", str(program_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    detect = module.detect_typed_math

    # Hard gate: existing unit tests
    for prompt, tool, arg in EXISTING_POSITIVE:
        res = detect(prompt)
        if res is None or (res.tool, res.argument) != (tool, arg):
            return {"combined_score": 0.0, "gate_failed": f"existing_pos: {prompt!r} -> {res!r}"}
    for prompt in EXISTING_NEGATIVE:
        res = detect(prompt)
        if res is not None:
            return {"combined_score": 0.0, "gate_failed": f"existing_neg: {prompt!r} -> {res!r}"}

    ext_pos_ok = 0
    for prompt, exp_tool, exp_text in EXTENDED_POSITIVE:
        res = detect(prompt)
        if res is not None and res.tool == exp_tool:
            tool_res = run_tool(res.tool, res.argument)
            if tool_res.code == "OK" and tool_res.text == exp_text:
                ext_pos_ok += 1

    ext_neg_ok = 0
    for prompt in EXTENDED_NEGATIVE:
        if detect(prompt) is None:
            ext_neg_ok += 1

    pos_rate = ext_pos_ok / len(EXTENDED_POSITIVE)
    neg_rate = ext_neg_ok / len(EXTENDED_NEGATIVE)
    # Weight false-positive avoidance heavily
    combined = 0.55 * pos_rate + 0.45 * neg_rate
    if ext_neg_ok < len(EXTENDED_NEGATIVE):
        combined *= 0.85  # penalty for any false positive
    return {
        "combined_score": round(combined, 6),
        "extended_positive_rate": round(pos_rate, 4),
        "extended_negative_rate": round(neg_rate, 4),
        "ext_pos_ok": ext_pos_ok,
        "ext_pos_total": len(EXTENDED_POSITIVE),
        "ext_neg_ok": ext_neg_ok,
        "ext_neg_total": len(EXTENDED_NEGATIVE),
    }


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "initial_program.py"
    print(json.dumps(evaluate(target), indent=2))

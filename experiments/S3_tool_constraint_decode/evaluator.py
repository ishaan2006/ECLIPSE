"""Evaluator for S3-TC01: Stage 3 tool-constraint token selection & constant gating."""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.stage3_calc_constraint import CALC_CLOSE_TOKEN_ID
from reference.stage3_tool_constraint import (
    ToolSpanConstraint,
    ToolSpanGrammar,
    load_tok_v1_pieces,
    piece_text,
)
from reference.stage3_tools import run_tool_span

VOCAB_PATH = REPOSITORY_ROOT / "datasets/stage3_tok_v1/tok_v1.vocab"


def _longest_match_tokens(text: str, pieces: list[str], candidate_ids: tuple[int, ...]) -> list[int]:
    by_text: dict[str, int] = {}
    for tid in candidate_ids:
        if tid != CALC_CLOSE_TOKEN_ID:
            by_text.setdefault(piece_text(pieces[tid]), tid)
    ids: list[int] = []
    offset = 0
    while offset < len(text):
        for length in range(len(text) - offset, 0, -1):
            tid = by_text.get(text[offset : offset + length])
            if tid is not None:
                ids.append(tid)
                offset += length
                break
        else:
            raise AssertionError(f"cannot tokenize {text[offset:]!r}")
    return ids


def _build_test_cases() -> list[dict]:
    cases: list[dict] = []
    # 1. Multi-digit numbers that share prefixes with constants 0..10 or unit constants (trap cases).
    trap_specs = [
        ("multiply 8 by 32", "8*32", ["32"]),
        ("add 351 and 905", "351+905", ["351", "905"]),
        ("divide 105 by 15", "105/15", ["105", "15"]),
        ("subtract 24 from 128", "128-24", ["128", "24"]),
        ("multiply 75 by 245", "75*245", ["75", "245"]),
        ("add 1008 and 52", "1008+52", ["1008", "52"]),
        ("multiply 12 by 365", "12*365", ["12", "365"]),
        ("divide 600 by 16", "600/16", ["600", "16"]),
        ("add 17 and 36", "17+36", ["17", "36"]),
        ("multiply 45 by 20", "45*20", ["45", "20"]),
        ("subtract 13 from 104", "104-13", ["104", "13"]),
        ("divide 256 by 16", "256/16", ["256", "16"]),
        ("multiply 3.5 by 24", "3.5*24", ["3.5", "24"]),
        ("add 1.75 and 10.5", "1.75+10.5", ["1.75", "10.5"]),
        ("multiply 19 by 83", "19*83", ["19", "83"]),
        ("divide 528 by 12", "528/12", ["528", "12"]),
        ("add 402 and 198", "402+198", ["402", "198"]),
        ("multiply 64 by 32", "64*32", ["64", "32"]),
        ("subtract 9 from 91", "91-9", ["91"]),
        ("add 71 and 29", "71+29", ["71", "29"]),
    ]
    for prompt, gold, trap_nums in trap_specs:
        cases.append({"kind": "trap", "prompt": prompt, "gold": gold, "trap_nums": trap_nums})

    # 2. Algebra word problems genuinely needing constants 0..10 (doubled=2, squared=^2, halved=0.5, etc.).
    algebra_specs = [
        ("a number doubled plus 5 is 17", "solve 2*x+5=17"),
        ("a number squared minus 16 is 0", "solve x^2-16=0"),
        ("three times a number minus 4 is 11", "solve 3*x-4=11"),
        ("a number halved plus 7 is 19", "solve 0.5*x+7=19"),
        ("expand x plus 2 times x minus 3", "expand (x+2)*(x-3)"),
        ("factor x squared minus 5 times x plus 6", "factor x^2-5*x+6"),
        ("length is 3 more than width and area is 40", "solve x*(x+3)=40"),
        ("two numbers add to 30 and differ by 4", "solve x+y=30;x-y=4"),
        ("four times a number plus 9 is 33", "solve 4*x+9=33"),
        ("square of a number plus 2 times the number is 24", "solve x^2+2*x=24"),
        ("five times x minus 10 is 25", "solve 5*x-10=25"),
        ("cube of x minus 8", "factor x^3-8"),
    ]
    for prompt, gold in algebra_specs:
        cases.append({"kind": "algebra", "prompt": prompt, "gold": gold, "trap_nums": []})

    # 3. Unit conversions genuinely needing unit constants (12, 60, 24, 365, 5280, 1000, 100, 16).
    unit_specs = [
        ("convert 96 inches to feet", "96/12"),
        ("convert 5 feet to inches", "5*12"),
        ("how many seconds in 4 minutes", "4*60"),
        ("how many hours in 3 days", "3*24"),
        ("convert 2 miles to feet", "2*5280"),
        ("convert 3500 meters to kilometers", "3500/1000"),
        ("how many days in 2 years", "2*365"),
        ("convert 48 ounces to pounds", "48/16"),
        ("convert 250 centimeters to meters", "250/100"),
        ("how many minutes in 2.5 hours", "2.5*60"),
    ]
    for prompt, gold in unit_specs:
        cases.append({"kind": "unit", "prompt": prompt, "gold": gold, "trap_nums": []})

    return cases


def _simulate_case(module, case: dict, pieces: list[str], premature_close_bias: float, rng: random.Random) -> dict:
    allowed_nums = module.allowed_numbers_for_context(case["prompt"])
    constraint = ToolSpanConstraint(case["prompt"], pieces)
    # Override grammar's allowed_numbers with the candidate's allowed_numbers_for_context
    constraint.grammar = ToolSpanGrammar(allowed_nums)
    gold_tokens = _longest_match_tokens(case["gold"], pieces, constraint.candidate_token_ids)
    gold_sequence = [*gold_tokens, CALC_CLOSE_TOKEN_ID]

    for step_idx, expected_tid in enumerate(gold_sequence):
        allowed = constraint.allowed_token_ids()
        if expected_tid not in allowed:
            return {"ok": False, "illegal": True, "truncated": False, "reason": f"gold token {expected_tid} blocked"}

        # Build simulated student logits: gold token has base logit 4.0 + noise,
        # other allowed tokens have 1.5 + noise, and if we are mid-number on a valid
        # constant prefix (e.g. '3' of '32'), closing/operator tokens get premature_close_bias!
        logits = [-10.0] * len(pieces)
        for tid in allowed:
            logits[tid] = 1.5 + rng.gauss(0.0, 0.35)
        logits[expected_tid] = 4.0 + rng.gauss(0.0, 0.35)

        if (
            premature_close_bias > 0.0
            and constraint.grammar.literal is not None
            and expected_tid != CALC_CLOSE_TOKEN_ID
            and piece_text(pieces[expected_tid]).isdigit()
        ):
            # Model sees a complete valid constant (like '3' or '10') and is tempted to close or emit an operator
            for tid in allowed:
                txt = piece_text(pieces[tid])
                if tid == CALC_CLOSE_TOKEN_ID or txt in ("+", "-", "*", "/", "^", "=", ";", ")"):
                    logits[tid] = 4.0 + premature_close_bias + rng.gauss(0.0, 0.2)

        chosen = int(module.select_next_token(constraint, logits, case["prompt"], pieces))
        if chosen not in allowed:
            return {"ok": False, "illegal": True, "truncated": False, "reason": f"illegal token {chosen}"}
        if chosen != expected_tid:
            truncated = (
                case["kind"] == "trap"
                and constraint.grammar.literal is not None
                and piece_text(pieces[expected_tid]).isdigit()
            )
            return {"ok": False, "illegal": False, "truncated": truncated, "reason": f"chose {chosen} != {expected_tid}"}
        constraint.advance(chosen)

    res = run_tool_span(constraint.text)
    return {"ok": res.code == "OK", "illegal": False, "truncated": False, "reason": res.code}


def evaluate(program_path: str | Path) -> dict:
    spec = importlib.util.spec_from_file_location("candidate_tc", str(program_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    pieces = load_tok_v1_pieces(VOCAB_PATH)
    cases = _build_test_cases()
    regimes = [("clean", 0.0), ("mild_bias", 1.2), ("strong_bias", 2.2)]

    total_runs = 0
    total_ok = 0
    trap_total = 0
    trap_preserved = 0
    const_total = 0
    const_ok = 0
    illegal_count = 0

    for seed_idx, (regime_name, bias) in enumerate(regimes):
        rng = random.Random(42 + seed_idx)
        for case in cases:
            out = _simulate_case(module, case, pieces, bias, rng)
            total_runs += 1
            if out["illegal"]:
                illegal_count += 1
            if out["ok"]:
                total_ok += 1
            if case["kind"] == "trap":
                trap_total += 1
                if out["ok"]:
                    trap_preserved += 1
            else:
                const_total += 1
                if out["ok"]:
                    const_ok += 1

    if illegal_count > 0:
        return {"combined_score": 0.0, "illegal_count": illegal_count}

    acc = total_ok / total_runs
    trap_rate = trap_preserved / trap_total
    const_rate = const_ok / const_total
    combined = 0.60 * acc + 0.25 * trap_rate + 0.15 * const_rate
    return {
        "combined_score": round(combined, 6),
        "overall_accuracy": round(acc, 4),
        "trap_preservation": round(trap_rate, 4),
        "genuine_constant_recall": round(const_rate, 4),
        "total_ok": total_ok,
        "total_runs": total_runs,
    }


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "initial_program.py"
    print(json.dumps(evaluate(target), indent=2))

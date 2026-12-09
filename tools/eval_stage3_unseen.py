"""tools/eval_stage3_unseen.py - Fresh unseen benchmark to check for overfitting.

Generates 60 brand-new prompts and expressions disjoint from train_v2_merged.jsonl,
test_v4, and eval_stage3_cas_linalg.py, verifies zero prompt overlap against the
training set, and evaluates the exported integer fast student model.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
from pathlib import Path

import numpy as np
import sentencepiece as spm

from reference.stage3_integer_model import IntegerStage3Model
from tools.build_stage3_calc2_train import compile_calc_eval_lib

REPO_ROOT = Path(__file__).resolve().parent.parent
TOK_MODEL = REPO_ROOT / "datasets/stage3_tok_v1/tok_v1.model"
TRAIN_MERGED = REPO_ROOT / "datasets/stage3_tool_train/train_v2_merged.jsonl"
CALC_SPAN_RE = re.compile(r"<calc>([^<]*)</calc>")

# 55 brand-new tool prompts + 5 non-math chat negative controls = 60 unseen cases
UNSEEN_TOOL_CASES: list[tuple[str, str, str]] = [
    # Core v1 (15)
    ("v1", "compute 17*24+19", "17*24+19"),
    ("v1", "what is gcd(84, 36)?", "gcd(84, 36)"),
    ("v1", "expand (x+7)*(x-9)", "expand (x+7)*(x-9)"),
    ("v1", "expand (2x+3)^2", "expand (2x+3)^2"),
    ("v1", "factor x^2-13x+42", "factor x^2-13x+42"),
    ("v1", "factor 540", "factor 540"),
    ("v1", "evaluate 3x^2-4x+2 at x=5", "at 3x^2-4x+2,x=5"),
    ("v1", "convert 3750 mm to m", "conv 3750 mm m"),
    ("v1", "convert 25 kg to lb", "conv 25 kg lb"),
    ("v1", "convert 50 c to f", "conv 50 c f"),
    ("v1", "solve 7x-13=22", "solve 7x-13=22"),
    ("v1", "solve x^2-9x+20=0", "solve x^2-9x+20=0"),
    ("v1", "solve 3x+y=11; x-y=1", "solve 3x+y=11; x-y=1"),
    ("v1", "solve x^3-12x^2+44x-48=0", "solve x^3-12x^2+44x-48=0"),
    ("v1", "solve -4x<=12", "solve -4x<=12"),
    # Calculus / ODE / Series / PF (15)
    ("cas", "differentiate x^5-2x^3+9x", "diff x^5-2x^3+9x"),
    ("cas", "find derivative of sin(8x)", "diff sin(8x)"),
    ("cas", "differentiate cos(9x)", "diff cos(9x)"),
    ("cas", "integrate x^2-6x+4", "int x^2-6x+4"),
    ("cas", "find integral of x*cos(6x)", "int x*cos(6x)"),
    ("cas", "integrate 1/(x*(x^11+1))", "int 1/(x*(x^11+1))"),
    ("cas", "limit of sin(11x)/x as x->0", "lim sin(11x)/x,0"),
    ("cas", "limit of (1+7/x)^x as x->inf", "lim (1+7/x)^x,inf"),
    ("cas", "solve ode y'+11y=0", "ode y'+11y=0"),
    ("cas", "solve differential equation y''+16y=0", "ode y''+16y=0"),
    ("cas", "solve ode y'+4y=8", "ode y'+4y=8"),
    ("cas", "maclaurin series of sin(x) to degree 6", "series sin(x),6"),
    ("cas", "maclaurin series of e^x to degree 5", "series e^x,5"),
    ("cas", "partial fractions of 1/(x^2-64)", "pf 1/(x^2-64)"),
    ("cas", "partial fractions of 1/(x^2-121)", "pf 1/(x^2-121)"),
    # LinAlg & Number Theory / Chem / Trig (20)
    ("linalg", "determinant of [[7,2],[3,4]]", "det [[7,2],[3,4]]"),
    ("linalg", "eigenvalues of [[7,0],[0,3]]", "eig [[7,0],[0,3]]"),
    ("linalg", "reduced row echelon form of [[2,4,8],[1,3,7]]", "rref [[2,4,8],[1,3,7]]"),
    ("linalg", "rank of [[3,6],[1,2]]", "rank [[3,6],[1,2]]"),
    ("linalg", "inverse of [[4,1],[3,1]]", "inv [[4,1],[3,1]]"),
    ("linalg", "solve linear system [[2,1,7],[1,-1,2]]", "linsolve [[2,1,7],[1,-1,2]]"),
    ("linalg", "null space of [[1,4]]", "null [[1,4]]"),
    ("linalg", "row space basis of [[3,6,9],[1,2,3]]", "rowspace [[3,6,9],[1,2,3]]"),
    ("linalg", "column space basis of [[1,3],[2,6]]", "colspace [[1,3],[2,6]]"),
    ("linalg", "transpose of [[7,8],[9,10]]", "trans [[7,8],[9,10]]"),
    ("linalg", "trace of [[9,2],[1,5]]", "trace [[9,2],[1,5]]"),
    ("linalg", "dot product of [[2,3]],[[4,5]]", "dot [[2,3]],[[4,5]]"),
    ("linalg", "cross product of [[0,1,0]],[[0,0,1]]", "cross [[0,1,0]],[[0,0,1]]"),
    ("linalg", "norm of [[6,8]]", "norm [[6,8]]"),
    ("linalg", "LU factorization of [[3,6],[2,5]]", "lu [[3,6],[2,5]]"),
    ("linalg", "QR decomposition of [[2,0],[2,2]]", "qr [[2,0],[2,2]]"),
    ("numchem", "prime factorization of 450", "pfac 450"),
    ("numchem", "euler totient phi(45)", "phi 45"),
    ("numchem", "compute 5^12 mod 19", "modpow 5,12,19"),
    ("numchem", "molar mass of MgCl2", "molar MgCl2"),
    # Word problems (5)
    ("word", "a rectangle is 5 cm longer than it is wide and has area 84 cm^2. find the width", "solve x^2+5x-84=0"),
    ("word", "two numbers add up to 74 and differ by 16. find the numbers", "solve x+y=74; x-y=16"),
    ("word", "8 times a number minus 9 equals 55. what is the number?", "solve 8x-9=55"),
    ("word", "if f(x) = 2x^2+5x-3, what is f(4)?", "at 2x^2+5x-3,x=4"),
    ("word", "a store sells 14 notebooks at 6 dollars each. how much is the total?", "14*6"),
]

UNSEEN_CHAT_NEGATIVES: list[str] = [
    "my desk is 2 m long and feels spacious",
    "good evening, can you browse wikipedia for me?",
    "thanks for the help today!",
    "i bought 5 apples and 3 oranges, just chatting",
    "can you open a website for me?",
]


def check_zero_overlap() -> int:
    train_prompts: set[str] = set()
    if TRAIN_MERGED.exists():
        for line in TRAIN_MERGED.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for t in row.get("turns", []):
                if t.get("role") == "user":
                    train_prompts.add(t["text"].strip().lower())
    all_unseen = [p for _, p, _ in UNSEEN_TOOL_CASES] + UNSEEN_CHAT_NEGATIVES
    overlaps = [p for p in all_unseen if p.strip().lower() in train_prompts]
    return len(overlaps)


def eval_greedy_expr(lib: ctypes.CDLL, expr: str) -> str:
    buf = ctypes.create_string_buffer(88)
    if lib.stage3_eval_calc_text(expr.encode("ascii"), buf, 88):
        return buf.value.decode("ascii")
    val = ctypes.c_int32(0)
    if lib.stage3_eval_calc_expression(expr.encode("ascii"), ctypes.byref(val)):
        return str(val.value)
    raise ValueError(f"C evaluator rejected unseen oracle expr: {expr!r}")


def generate_greedy(model: IntegerStage3Model, sp: spm.SentencePieceProcessor, prompt: str, max_tokens: int = 48) -> str:
    ids = [sp.piece_to_id("<ste>"), sp.piece_to_id("<user>"), *sp.encode(prompt, out_type=int), sp.piece_to_id("<bot>")]
    logits = model.forward_sequence(ids)[-1]
    out_ids: list[int] = []
    eos_id = sp.eos_id()
    for _ in range(max_tokens):
        nxt = int(np.argmax(logits))
        if nxt == eos_id:
            break
        out_ids.append(nxt)
        logits = model.forward_sequence([*ids, *out_ids])[-1]
    return sp.decode(out_ids)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integer-model", nargs=2, required=True, metavar=("JSON", "BLOB"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    overlap = check_zero_overlap()
    if overlap:
        raise RuntimeError(f"Found {overlap} overlapping prompts in train_v2_merged.jsonl!")

    lib = compile_calc_eval_lib()
    model = IntegerStage3Model.from_files(Path(args.integer_model[0]), Path(args.integer_model[1]))
    sp = spm.SentencePieceProcessor(model_file=str(TOK_MODEL))

    by_group: dict[str, list[bool]] = {"v1": [], "cas": [], "linalg": [], "numchem": [], "word": [], "chat": []}
    failures: list[dict] = []

    for group, prompt, expected_cmd in UNSEEN_TOOL_CASES:
        expected_out = eval_greedy_expr(lib, expected_cmd)
        reply = generate_greedy(model, sp, prompt)
        m = CALC_SPAN_RE.search(reply)
        got_cmd = m.group(1) if m else ""
        got_out = ""
        ok = False
        if got_cmd:
            buf = ctypes.create_string_buffer(88)
            if lib.stage3_eval_calc_text(got_cmd.encode("ascii"), buf, 88):
                got_out = buf.value.decode("ascii")
            else:
                val = ctypes.c_int32(0)
                if lib.stage3_eval_calc_expression(got_cmd.encode("ascii"), ctypes.byref(val)):
                    got_out = str(val.value)
            ok = got_out == expected_out
        by_group[group].append(ok)
        if not ok:
            failures.append({"group": group, "prompt": prompt, "expected": expected_cmd, "got": got_cmd, "reply": reply})

    for prompt in UNSEEN_CHAT_NEGATIVES:
        reply = generate_greedy(model, sp, prompt)
        ok = "<calc>" not in reply
        by_group["chat"].append(ok)
        if not ok:
            failures.append({"group": "chat", "prompt": prompt, "expected": "NO <calc>", "got": reply, "reply": reply})

    total_ok = sum(sum(v) for v in by_group.values())
    total_n = sum(len(v) for v in by_group.values())
    print(f"Unseen generalization eval (0 train overlap): {total_ok}/{total_n} ({total_ok/total_n:.3f})")
    for g, vals in by_group.items():
        print(f"  {g:10s}: {sum(vals)}/{len(vals)} ({sum(vals)/len(vals):.3f})")
    if args.out:
        args.out.write_text(json.dumps({"passed": total_ok, "total": total_n, "by_group": {k: [sum(v), len(v)] for k, v in by_group.items()}, "failures": failures}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

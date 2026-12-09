"""tools/eval_stage3_cas_linalg.py - Held-out CAS & linear algebra evaluation for Stage 3."""

from __future__ import annotations

import argparse
import ctypes
import json
import re
from pathlib import Path

import numpy as np
import sentencepiece as spm

from reference.stage3_integer_model import IntegerStage3Model
from tools.build_stage3_calc2_train import compile_calc_eval_lib, eval_calc_text

REPO_ROOT = Path(__file__).resolve().parent.parent
TOK_MODEL = REPO_ROOT / "datasets/stage3_tok_v1/tok_v1.model"
CALC_SPAN_RE = re.compile(r"<calc>([^<]*)</calc>")

# Held-out natural-language prompts disjoint from train_calc2_ext.jsonl
HELD_OUT_CAS_LINALG: list[tuple[str, str]] = [
    ("differentiate x^4-3x^2+7x", "diff x^4-3x^2+7x"),
    ("find derivative of sin(4x)", "diff sin(4x)"),
    ("integrate x*cos(x)", "int x*cos(x)"),
    ("find integral of 1/(x^2+1)", "int 1/(x^2+1)"),
    ("limit of sin(5x)/x as x->0", "lim sin(5x)/x,0"),
    ("solve differential equation y'+4y=0", "ode y'+4y=0"),
    ("solve ode y''+9y=0", "ode y''+9y=0"),
    ("taylor series of cos(x) to degree 4", "series cos(x),4"),
    ("partial fractions of 1/(x^2-4)", "pf 1/(x^2-4)"),
    ("determinant of [[3,1],[2,5]]", "det [[3,1],[2,5]]"),
    ("eigenvalues of [[5,0],[0,2]]", "eig [[5,0],[0,2]]"),
    ("rref of [[1,2,3],[0,1,4]]", "rref [[1,2,3],[0,1,4]]"),
    ("rank of [[1,2],[2,4]]", "rank [[1,2],[2,4]]"),
    ("inverse of [[3,1],[2,1]]", "inv [[3,1],[2,1]]"),
    ("solve linear system [[1,1,5],[1,-1,1]]", "linsolve [[1,1,5],[1,-1,1]]"),
    ("null space of [[1,3]]", "null [[1,3]]"),
    ("transpose of [[1,2],[3,4]]", "trans [[1,2],[3,4]]"),
    ("trace of [[4,1],[2,7]]", "trace [[4,1],[2,7]]"),
    ("dot product of [[1,2]],[[3,5]]", "dot [[1,2]],[[3,5]]"),
    ("LU factorization of [[1,2],[3,4]]", "lu [[1,2],[3,4]]"),
    ("QR decomposition of [[1,0],[1,1]]", "qr [[1,0],[1,1]]"),
    ("expand (x+3)*(x-4)", "expand (x+3)*(x-4)"),
    ("evaluate x^2+3,x=2", "at x^2+3,x=2"),
    ("convert 1000 mm m", "conv 1000 mm m"),
    ("prime factorization of 180", "pfac 180"),
    ("euler totient phi(24)", "phi 24"),
    ("compute 2^10 mod 13", "modpow 2,10,13"),
    ("molar mass of NH3", "molar NH3"),
    ("evaluate sin(pi/6)", "trig sin(pi/6)"),
    ("solve right triangle legs 6 and 8", "tri right,6,8"),
]


def generate_greedy(model: IntegerStage3Model, sp: spm.SentencePieceProcessor, prompt: str, max_tokens: int = 48) -> str:
    ste_id = sp.piece_to_id("<ste>")
    user_id = sp.piece_to_id("<user>")
    bot_id = sp.piece_to_id("<bot>")
    eos_id = sp.eos_id()
    ids = [ste_id, user_id, *sp.encode(prompt, out_type=int), bot_id]
    logits = model.forward_sequence(ids)[-1]
    out_ids: list[int] = []
    for _ in range(max_tokens):
        nxt = int(np.argmax(logits))
        if nxt == eos_id:
            break
        out_ids.append(nxt)
        logits = model.forward_sequence([*ids, *out_ids])[-1]
    return sp.decode(out_ids)


def evaluate_cas_linalg(json_path: Path, bin_path: Path) -> dict:
    lib = compile_calc_eval_lib()
    model = IntegerStage3Model.from_files(json_path, bin_path)
    sp = spm.SentencePieceProcessor(model_file=str(TOK_MODEL))

    passed = 0
    details: list[dict] = []
    for prompt, expected_cmd in HELD_OUT_CAS_LINALG:
        expected_out = eval_calc_text(lib, expected_cmd)
        reply = generate_greedy(model, sp, prompt)
        m = CALC_SPAN_RE.search(reply)
        got_cmd = m.group(1) if m else ""
        got_out = ""
        ok = False
        if got_cmd:
            buf = ctypes.create_string_buffer(88)
            if lib.stage3_eval_calc_text(got_cmd.encode("ascii"), buf, 88):
                got_out = buf.value.decode("ascii")
                ok = got_out == expected_out
        if ok:
            passed += 1
        details.append({
            "prompt": prompt,
            "expected_cmd": expected_cmd,
            "expected_out": expected_out,
            "reply": reply,
            "got_cmd": got_cmd,
            "got_out": got_out,
            "ok": ok,
        })
    return {"passed": passed, "total": len(HELD_OUT_CAS_LINALG), "rate": passed / len(HELD_OUT_CAS_LINALG), "details": details}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integer-model", nargs=2, required=True, metavar=("JSON", "BLOB"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = evaluate_cas_linalg(Path(args.integer_model[0]), Path(args.integer_model[1]))
    print(f"CAS/LinAlg held-out: {report['passed']}/{report['total']} ({report['rate']:.3f})")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

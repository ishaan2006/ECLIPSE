#!/usr/bin/env python3
"""tools/eval_stage3_step1_router.py - Apples-to-apples s3-cas-headroom routing & chaining eval."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import sentencepiece as spm

from reference.stage3_integer_model import IntegerStage3Model
from tools.build_stage3_calc2_train import compile_calc_eval_lib, eval_calc_text
from tools.eval_stage3_cas_linalg import HELD_OUT_CAS_LINALG, TOK_MODEL, generate_greedy
from tools.eval_stage3_unseen import UNSEEN_TOOL_CASES

CALC_RE = re.compile(r"<calc>([^<]*)</calc>")
DEAD_PREFIXES = ("conv ", "molar ", "tri ", "lu ", "qr ", "diag ", "orth ", "pfac ", "phi ", "modpow ", "invmod ")

CHAIN_CASES = [
    ("chain", "find critical points of x^2-6x+5", "diff x^2-6x+5 & solve ans=0"),
    ("chain", "where is the derivative of 2x^2-12x+1 equal to 0", "diff 2x^2-12x+1 & solve ans=0"),
    ("chain", "find slope of x^2+3x+1 at x=4", "diff x^2+3x+1 & at ans,x=4"),
    ("chain", "derivative of 3x^2-5x at x=2", "diff 3x^2-5x & at ans,x=2"),
    ("chain", "expand (x+4)(x-7) and factor", "expand (x+4)(x-7) & factor ans"),
]


def is_live_cmd(cmd: str) -> bool:
    c = cmd.strip().lower()
    return not c.startswith(DEAD_PREFIXES)


def run_eval(json_path: Path, bin_path: Path) -> dict:
    lib = compile_calc_eval_lib()
    model = IntegerStage3Model.from_files(json_path, bin_path)
    sp = spm.SentencePieceProcessor(model_file=str(TOK_MODEL))

    # 1. Live CAS/LinAlg cases from eval_stage3_cas_linalg
    cas_live = []
    for p, cmd in HELD_OUT_CAS_LINALG:
        if not is_live_cmd(cmd):
            continue
        try:
            eval_calc_text(lib, cmd)
            cas_live.append((p, cmd))
        except Exception:
            continue
    cas_pass = 0
    cas_fails = []
    for prompt, expected_cmd in cas_live:
        expected_out = eval_calc_text(lib, expected_cmd)
        reply = generate_greedy(model, sp, prompt)
        m = CALC_RE.search(reply)
        got_cmd = m.group(1).strip() if m else ""
        got_out = ""
        if got_cmd:
            try:
                got_out = eval_calc_text(lib, got_cmd)
            except Exception:
                got_out = ""
        ok = bool(got_out) and got_out == expected_out
        if ok:
            cas_pass += 1
        else:
            cas_fails.append({"prompt": prompt, "expected": expected_cmd, "got": got_cmd, "reply": reply[:80]})

    # 2. Live Unseen cases from eval_stage3_unseen
    unseen_live = []
    for grp, p, cmd in UNSEEN_TOOL_CASES:
        if cmd is not None and not is_live_cmd(cmd):
            continue
        if cmd is not None:
            try:
                eval_calc_text(lib, cmd)
            except Exception:
                continue
        unseen_live.append((grp, p, cmd))
    unseen_pass = 0
    by_group: dict[str, list[int]] = {}
    unseen_fails = []
    for grp, prompt, expected_cmd in unseen_live:
        by_group.setdefault(grp, [0, 0])
        by_group[grp][1] += 1
        reply = generate_greedy(model, sp, prompt)
        m = CALC_RE.search(reply)
        got_cmd = m.group(1).strip() if m else ""
        if expected_cmd is None:
            ok = not bool(m)
        else:
            expected_out = eval_calc_text(lib, expected_cmd)
            got_out = ""
            if got_cmd:
                try:
                    got_out = eval_calc_text(lib, got_cmd)
                except Exception:
                    got_out = ""
            ok = bool(got_out) and got_out == expected_out
        if ok:
            unseen_pass += 1
            by_group[grp][0] += 1
        else:
            unseen_fails.append({"group": grp, "prompt": prompt, "expected": expected_cmd or "NO <calc>", "got": got_cmd})

    # 3. Multi-step & chaining cases
    chain_pass = 0
    chain_fails = []
    for _, prompt, expected_cmd in CHAIN_CASES:
        expected_out = eval_calc_text(lib, expected_cmd)
        reply = generate_greedy(model, sp, prompt)
        m = CALC_RE.search(reply)
        got_cmd = m.group(1).strip() if m else ""
        got_out = ""
        if got_cmd:
            try:
                got_out = eval_calc_text(lib, got_cmd)
            except Exception:
                got_out = ""
        ok = bool(got_out) and got_out == expected_out
        if ok:
            chain_pass += 1
        else:
            chain_fails.append({"prompt": prompt, "expected": expected_cmd, "got": got_cmd, "reply": reply[:80]})

    return {
        "cas_linalg_live": {"passed": cas_pass, "total": len(cas_live), "rate": round(cas_pass / len(cas_live), 4), "fails": cas_fails},
        "unseen_live": {"passed": unseen_pass, "total": len(unseen_live), "rate": round(unseen_pass / len(unseen_live), 4), "by_group": by_group, "fails": unseen_fails},
        "chain": {"passed": chain_pass, "total": len(CHAIN_CASES), "rate": round(chain_pass / len(CHAIN_CASES), 4), "fails": chain_fails},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--integer-model", nargs=2, required=True, metavar=("JSON", "BLOB"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = run_eval(Path(args.integer_model[0]), Path(args.integer_model[1]))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("cas_linalg_live:", report["cas_linalg_live"]["passed"], "/", report["cas_linalg_live"]["total"], report["cas_linalg_live"]["rate"])
    print("unseen_live:", report["unseen_live"]["passed"], "/", report["unseen_live"]["total"], report["unseen_live"]["rate"], report["unseen_live"]["by_group"])
    print("chain:", report["chain"]["passed"], "/", report["chain"]["total"], report["chain"]["rate"])


if __name__ == "__main__":
    main()

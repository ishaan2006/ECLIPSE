#!/usr/bin/env python3
"""Build the Stage 3 tool-use training set (train_v1) next to the locked test set.

    python -m tools.build_stage3_tool_train             # writes datasets/stage3_tool_train/ (git-ignored)
    python -m tools.build_stage3_tool_train --dry-run   # builds and checks, writes nothing

Same machinery as the test set (tools/build_stage3_tool_testset.py): every tool row is built backward from a chosen
answer, run through the reference tools, and checked against the independent oracle. Differences:

* Only templates that are NOT held out are used (held-out wording stays unseen). Draws use their own RNG namespace.
* A row is dropped if its first user turn or whole conversation hash is in golden/stage3_toolset/locked_prompt_hashes.txt,
  or if any tool call (spaces removed, length >= 7) hash is in locked_call_hashes.txt.
* Existing arithmetic rows and chat rows are replayed (they keep their own style tags) so the mix keeps general chat.
* Reply texts for refuse, ask and chat rows are PLACEHOLDERS (owner decision 2026-11-17) and will be regenerated.

Python 3.10 compatible. The output is data: it is never committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.stage3_tool_constraint import allowed_numbers_for_context, span_text_is_accepted
from reference.stage3_tool_runtime import conversation_segments, encode_segments
from reference.stage3_tools import run_tool_span
from tools import build_stage3_tool_testset as testset
from tools import stage3_train_chat_templates, stage3_train_templates  # noqa: F401  (register the training-only templates)
from tools.ffn_observatory.research.probe_split import prompt_hash

VERSION = "train_v1"
RNG_NAMESPACE = "train_v1"
SEED = 20261118
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "datasets/stage3_tool_train"
LOCKED_DIRECTORY = REPOSITORY_ROOT / "golden/stage3_toolset"
REPLAY_FILES = {
    "replay_arithmetic": REPOSITORY_ROOT / "datasets/stage3_chat/arithmetic/arith_unit_train.jsonl",
    "replay_chat": REPOSITORY_ROOT / "datasets/stage3_chat/train/chat_train.jsonl",
}
# Draws per template = template.count * multiplier. Small phrase spaces stop early when duplicates run out.
MULTIPLIER_BY_BEHAVIOR_GROUP = {"tool": 60, "typed": 15, "followup": 50, "mixed": 35, "refuse": 50, "ask": 50, "chat": 6,
                                "check": 0}  # check_work rows need the line checker, which does not exist yet
# Drop off-target trivia templates (world capitals, periodic table, month numbers) and keep mixed CH13..CH16 full weight
TEMPLATE_MULTIPLIER_OVERRIDE = {
    "CH11": 0, "CH12": 2, "CH17": 0, "CH18": 0, "CH19": 0,
    "CH02": 3, "CH03": 3, "CH05": 3, "CH08": 3, "CH09": 3, "CH10": 3, "CH20": 3, "CH21": 3, "CH22": 3,
    "CH13": 30, "CH14": 30, "CH15": 30, "CH16": 30,
}
DISTRACTOR_ROWS_PER_BASE = 45
CATEGORY_GROUP = {"typed_calc": "typed", "typed_solve": "typed", "typed_expand": "typed", "typed_factor": "typed", "typed_integral": "typed",
                  "typed_convert": "typed", "typed_evaluate": "typed", "tool_error": "refuse",
                  "oos_math": "refuse", "oos_other": "refuse", "missing_input": "ask", "chat": "chat",
                  "fact_question": "chat", "followup": "followup", "mixed_turn": "mixed", "check_work": "check"}


def group_of(category: str) -> str:
    return CATEGORY_GROUP.get(category, "tool")


def read_lines(path: Path) -> set[str]:
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def row_call_hashes(row: dict) -> list[str]:
    return [hashlib.sha256(call["code"].replace(" ", "").encode()).hexdigest()
            for call in row["gold"].get("calls", []) if len(call["code"].replace(" ", "")) >= testset.MINIMUM_LOCKED_CALL_LENGTH]


def row_prompt_hashes(row: dict) -> list[str]:
    users = [t["text"] for t in row["turns"] if t["role"] == "user"]
    hashes = [prompt_hash(users[0])]
    if len(users) > 1:
        hashes.append(testset.conversation_hash(users))
    else:
        hashes.append(prompt_hash(users[-1]))
    # Every user turn too (a remark after a math answer must not carry a locked test prompt as its earlier turn).
    hashes.extend(prompt_hash(text) for text in users)
    hashes.extend(prompt_hash(user) for user, _ in row.get("history", []) or [])
    return hashes


def build_generated(locked_prompts: set[str], locked_calls: set[str]) -> tuple[list[dict], dict]:
    saved_version = testset.VERSION
    saved_flag = testset.INCLUDE_INJECTED_IN_REPLY_BUDGET
    testset.TOKENIZER = testset.load_tokenizer()
    testset.VERSION = VERSION
    testset.INCLUDE_INJECTED_IN_REPLY_BUDGET = True  # train rows must fit the real 45-token cap, injected result included
    try:
        return _build_generated(locked_prompts, locked_calls)
    finally:
        testset.VERSION = saved_version  # the test set builder shares this module state
        testset.INCLUDE_INJECTED_IN_REPLY_BUDGET = saved_flag


def _build_generated(locked_prompts: set[str], locked_calls: set[str]) -> tuple[list[dict], dict]:
    blocked, existing_rows = testset.existing_hashes()
    blocked |= locked_prompts
    seen: set[str] = set()
    dropped: Counter = Counter()
    rows: list[dict] = []
    usable = [t for t in testset.REGISTRY if not t.held_out]
    for template in usable:
        multiplier = TEMPLATE_MULTIPLIER_OVERRIDE.get(template.id, MULTIPLIER_BY_BEHAVIOR_GROUP[group_of(template.category)])
        if multiplier == 0:
            continue
        rng = random.Random(f"{RNG_NAMESPACE}:{SEED}:{template.id}")
        rows.extend(testset.draw_rows(template, rng, seen, blocked, dropped, base_count=template.count * multiplier))
    by_id = {t.id: t for t in usable}
    for base in testset.DISTRACTOR_BASES:
        if base not in by_id:
            continue
        rng = random.Random(f"{RNG_NAMESPACE}:{SEED}:D-{base}")
        rows.extend(testset.draw_rows(by_id[base], rng, seen, blocked, dropped, category="distractor_word", template_id=f"D-{base}",
                                      base_count=DISTRACTOR_ROWS_PER_BASE, wrap=testset.distractor_wrap))
    kept = []
    for row in rows:
        problem = segment_budget_problem(row)
        if problem:
            dropped[problem] += 1
            continue
        if any(h in locked_calls for h in row_call_hashes(row)):
            dropped["call_in_locked_set"] += 1
            continue
        if any(h in locked_prompts for h in row_prompt_hashes(row)):
            dropped["prompt_in_locked_set"] += 1
            continue
        row["split"] = VERSION
        row["source"] = "generated"
        kept.append(row)
    for number, row in enumerate(kept, 1):
        row["id"] = f"{VERSION}-{number:06d}-{row['template_id']}"
    return kept, {"existing_rows_hashed": existing_rows, "dropped": dict(dropped)}


# Categories whose old rows teach behavior the new tools replace: unit factors written as constants (now `conv`) and the
# old 24-bit error text (now tool tags such as "ERR range").
REPLAY_DROPPED_CATEGORIES = {"unit conversion", "reverse conversion", "calc errors", "arithmetic and units", "arithmetic-units",
                             "arithmetic_units"}


def segment_budget_problem(row: dict) -> str | None:
    """The runtime encodes every piece on its own and spends the 45-token reply cap on injected results too, so count it that way."""
    prompt_segments, reply_segments, _ = conversation_segments(row)
    reply = len(encode_segments(testset.TOKENIZER, [text for text, _ in reply_segments]))
    context = len(encode_segments(testset.TOKENIZER, prompt_segments)) + reply
    if reply > testset.REPLY_TOKEN_CAP:
        return "reply_over_cap"
    if context > testset.CONTEXT_TOKEN_CAP - testset.CONTEXT_MARGIN:
        return "context_over_cap"
    return None


def replay_row_problem(row: dict) -> str | None:
    """Why an old row cannot be replayed with the current tools, or None. Every call must give exactly the injected result
    the reference tools give now (the old evaluator truncated division), and the decode constraint must allow it."""
    if row.get("category") in REPLAY_DROPPED_CATEGORIES:
        return "category_replaced_by_new_tools"
    turns = row["turns"]
    previous = None
    for index, turn in enumerate(turns):
        if turn["role"] != "bot":
            continue
        for match in re.finditer(r"<calc>([^<]*)</calc>(ERR|-?\d+)", turn["text"]):
            result = run_tool_span(match.group(1), previous)
            previous = result
            if result.injected_text != match.group(2):
                return "result_differs_from_current_tools"
            context = "\n".join(t["text"] for t in turns[:index]) + "\n" + turn["text"][:match.start()]
            if not span_text_is_accepted(match.group(1), allowed_numbers_for_context(context), ans_available="<calc>" in context):
                return "call_not_writable_under_constraint"
    return segment_budget_problem(row)


def load_replay(locked_prompts: set[str]) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    info: dict = {}
    for source, path in REPLAY_FILES.items():
        if not path.is_file():
            info[source] = "missing"
            continue
        kept = skipped = 0
        problems: Counter = Counter()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            problem = replay_row_problem(row)
            if problem:
                problems[problem] += 1
                continue
            users = [t["text"] for t in row["turns"] if t["role"] == "user"]
            if any(h in locked_prompts for h in (prompt_hash(users[0]), testset.conversation_hash(users))):
                skipped += 1
                continue
            row["source"] = source
            row["split"] = VERSION
            row["id"] = f"{VERSION}-{source}-{number:06d}"
            rows.append(row)
            kept += 1
        info[source] = {"kept": kept, "skipped_locked": skipped, "dropped": dict(problems)}
    return rows, info


def summarize(rows: list[dict]) -> dict:
    def label(row: dict) -> str:
        return row.get("gold", {}).get("behavior") or row.get("category", "replay")
    return {"rows": len(rows),
            "by_source": dict(sorted(Counter(r["source"] for r in rows).items())),
            "by_behavior_or_category": dict(sorted(Counter(label(r) for r in rows).items())),
            "by_style": dict(sorted(Counter(r.get("style", "?") for r in rows).items()))}


def build_v2_supplement_rows(seed: int = SEED) -> list[dict]:
    """Generate verified v2 extended-tool training rows across Tiers 1–3 (`stage3_tools_v2`).

    For calls that overlap `O02/O04/O05/O06/O07/O08/O09/O10/O14`, the `<calc>...</calc>` call is identical to v1 while
    the injected output after `</calc>` is the solved v2 result (so the model learns both: if the runtime injects
    `no <tag>` it refuses, and if the v2 runtime injects the solved value it finishes with `.`). Direct v2 commands use
    `diff`, `mean`, `var`, `sd`, `linreg`, `det`, `matmul`, `inv`, and `csolve`.
    """
    from reference.stage3_tools_v2 import run_tool_span_v2

    rng = random.Random(f"{RNG_NAMESPACE}:{seed}:v2_supplement")
    specs: list[tuple[str, str, str]] = []  # (category, user_prompt, call_code)

    for _ in range(80):
        # Tier 1.1: diff (typed command prefix)
        a, b, k = rng.randint(2, 9), rng.randint(1, 12), rng.randint(2, 5)
        specs.append(("v2_diff", f"diff {a}x^{k}+{b}x", f"diff {a}*x^{k}+{b}*x"))
        specs.append(("v2_diff", f"diff sin({a}x)", f"diff sin({a}*x)"))
        specs.append(("v2_diff", f"diff cos({a}x)", f"diff cos({a}*x)"))
        specs.append(("v2_diff", f"diff e^({a}x)", f"diff e^({a}*x)"))

        # Tier 1.2: high-degree expand / int / fac
        d = rng.randint(5, 7)
        c = rng.randint(1, 5)
        specs.append(("v2_poly", f"expand (x+{c})^5", f"expand (x+{c})^5"))
        specs.append(("v2_poly", f"integrate x^{d}", f"int x^{d}"))
        sq = c * c
        specs.append(("v2_poly", f"factor x^6-{sq}", f"fac x^6-{sq}"))

        # Tier 1.3: linear inequalities (command prefix `ineq` / `solve_ineq` + post-calc conditioning)
        m_coef = rng.choice([-4, -3, -2, 2, 3, 4, 5])
        x0 = rng.randint(-6, 8)
        b_c = rng.randint(-10, 10)
        rhs_v = m_coef * x0 + b_c
        op = rng.choice(["<", ">", "<=", ">="])
        b_str = f"+{b_c}" if b_c >= 0 else str(b_c)
        specs.append(("v2_ineq", f"ineq {m_coef}x{b_str}{op}{rhs_v}", f"solve {m_coef}*x{b_str}{op}{rhs_v}"))

        # Tier 1.4: abs equations (post-</calc> conditioning on solved roots)
        k_abs = rng.randint(1, 9)
        r_abs = rng.randint(1, 12)
        specs.append(("v2_abs", f"solve abs(x-{k_abs})={r_abs}", f"solve abs(x-{k_abs})={r_abs}"))

        # Tier 1.5: rational equations
        d_val = rng.randint(2, 7)
        q_val = rng.randint(2, 6)
        specs.append(("v2_rat", f"solve x/(x-{d_val})={q_val}", f"solve x/(x-{d_val})={q_val}"))

        # Tier 1.6: radical equations
        s_val = rng.randint(1, 15)
        rt_val = rng.randint(2, 7)
        specs.append(("v2_rad", f"solve sqrt(x+{s_val})={rt_val}", f"solve sqrt(x+{s_val})={rt_val}"))

        # Tier 2.7: irrational cubics
        p_c = rng.randint(1, 6)
        q_c = rng.randint(2, 15)
        specs.append(("v2_cubic", f"solve x^3-{p_c}x-{q_c}=0", f"solve x^3-{p_c}*x-{q_c}=0"))

        # Tier 2.8: 4-unknown linear systems
        va, vb, vc, vd = (rng.randint(1, 6) for _ in range(4))
        eq4 = f"solve a+b+c+d={va+vb+vc+vd}; a-b={va-vb}; c-d={vc-vd}; 2*a+c={2*va+vc}"
        specs.append(("v2_sys4", eq4, eq4))

        # Tier 2.9: statistics (`mean`, `var`, `sd`, `linreg`)
        n1 = rng.randint(1, 10)
        step_s = rng.randint(1, 5)
        seq_s = f"{n1},{n1+step_s},{n1+2*step_s},{n1+3*step_s}"
        specs.append(("v2_stats", f"mean {seq_s}", f"mean {seq_s}"))
        specs.append(("v2_stats", f"var {seq_s}", f"var {seq_s}"))
        specs.append(("v2_stats", f"sd {seq_s}", f"sd {seq_s}"))
        m_lr, b_lr = rng.randint(1, 5), rng.randint(0, 6)
        pts = f"(1,{m_lr+b_lr}),(2,{2*m_lr+b_lr}),(3,{3*m_lr+b_lr})"
        specs.append(("v2_stats", f"linreg {pts}", f"linreg {pts}"))

        # Tier 2.10: complex numbers (`csolve` and `(a+bi)*(c+di)`)
        ra, ia, rb, ib = (rng.randint(1, 6) for _ in range(4))
        specs.append(("v2_complex", f"({ra}+{ia}i)*({rb}-{ib}i)", f"({ra}+{ia}*i)*({rb}-{ib}*i)"))
        im_r = rng.randint(1, 9)
        specs.append(("v2_complex", f"csolve x^2+{im_r*im_r}=0", f"csolve x^2+{im_r*im_r}=0"))

        # Tier 2.11: matrices (`det`, `matmul`, `inv`)
        m11, m12, m21, m22 = (rng.randint(1, 6) for _ in range(4))
        if m11 * m22 - m12 * m21 != 0:
            mat_s = f"[[{m11},{m12}],[{m21},{m22}]]"
            specs.append(("v2_matrix", f"det {mat_s}", f"det {mat_s}"))
            specs.append(("v2_matrix", f"inv {mat_s}", f"inv {mat_s}"))

        # Tier 3.12: nonlinear 2x2 systems
        rx, ry = rng.randint(1, 7), rng.randint(1, 7)
        specs.append(("v2_nonlin", f"solve x*y={rx*ry}; x+y={rx+ry}", f"solve x*y={rx*ry};x+y={rx+ry}"))

        # Tier 3.13: trig, exponentials & logs
        ang = rng.choice([0, 30, 45, 60, 90])
        fn_t = rng.choice(["sin", "cos", "tan"] if ang != 90 else ["sin", "cos"])
        specs.append(("v2_trans", f"{fn_t}({ang})", f"{fn_t}({ang})"))
        base_l = rng.choice([2, 3, 5, 10])
        exp_l = rng.randint(2, 4)
        specs.append(("v2_trans", f"log({base_l},{base_l**exp_l})", f"log({base_l},{base_l**exp_l})"))
        specs.append(("v2_trans", f"solve {base_l}^x={base_l**exp_l}", f"solve {base_l}^x={base_l**exp_l}"))

        # Tier 3.14: elementary integrals
        k_i = rng.randint(2, 6)
        specs.append(("v2_int", f"int sin({k_i}x)", f"int sin({k_i}*x)"))
        specs.append(("v2_int", f"int cos({k_i}x)", f"int cos({k_i}*x)"))
        specs.append(("v2_int", f"int e^({k_i}x)", f"int e^({k_i}*x)"))

    out_rows: list[dict] = []
    seen_calls: set[str] = set()
    for idx, (cat, u_text, call_code) in enumerate(specs, 1):
        key = f"{u_text}|{call_code}"
        if key in seen_calls:
            continue
        seen_calls.add(key)
        res = run_tool_span_v2(call_code)
        if res.code != "OK" or not res.text:
            continue
        bot_text = f"<calc>{call_code}</calc>{res.injected_text}."
        row = {
            "id": f"{VERSION}-v2-{idx:05d}",
            "split": VERSION,
            "source": "generated_v2",
            "style": "ste",
            "category": cat,
            "template_id": cat,
            "turns": [
                {"role": "user", "text": u_text},
                {"role": "bot", "text": bot_text},
            ],
            "gold": {
                "behavior": "typed" if cat.startswith("v2_") else "tool",
                "path": "model",
                "calls": [{"code": call_code, "tool": res.tool}],
            },
        }
        if segment_budget_problem(row) is None:
            out_rows.append(row)
    return out_rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    locked_prompts = read_lines(LOCKED_DIRECTORY / "locked_prompt_hashes.txt")
    locked_calls = read_lines(LOCKED_DIRECTORY / "locked_call_hashes.txt")
    generated, info = build_generated(locked_prompts, locked_calls)
    replay, replay_info = load_replay(locked_prompts)
    v2_rows = build_v2_supplement_rows(SEED)
    rows = generated + replay + v2_rows
    random.Random(f"{RNG_NAMESPACE}:{SEED}:shuffle").shuffle(rows)
    summary = summarize(rows)
    chat_like = sum(1 for r in rows if r.get("gold", {}).get("behavior") == "chat" or r["source"] == "replay_chat")
    print(json.dumps({**summary, "generated": len(generated), "replay": replay_info, "dropped": info["dropped"],
                      "chat_share": round(chat_like / max(1, len(rows)), 3)}, indent=1))
    if args.dry_run:
        return 0
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIRECTORY / f"{VERSION}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    manifest = {"version": VERSION, "seed": SEED, "summary": summary, "replay": replay_info, "build_info": info,
                "locked_prompt_hash_count": len(locked_prompts), "locked_call_hash_count": len(locked_calls),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "held_out_template_ids_excluded": sorted({t.id for t in testset.REGISTRY if t.held_out}),
                "placeholders": ["reply text of refuse, ask, chat rows", "refusal format (oos token vs plain text)"],
                "not_included": ["check_work rows (no line checker yet)", "normal-style tool rows (all generated rows use ste)"]}
    (OUTPUT_DIRECTORY / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

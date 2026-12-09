#!/usr/bin/env python3
"""tools/build_stage3_step1_router_train.py - Build CAS-verified Step 1 tool-router dataset.

Generates:
1. datasets/stage3_tool_train/train_step1_router.jsonl
   - Contrastive CAS & LinAlg routing examples (varied phrasing & numbers)
   - Multi-step `&` chaining (`ans`) examples
   - `step` prefix examples
   - Clean refusals for tools removed in s3-cas-headroom (conv, molar, tri, lu, qr, diag, orth, etc.)
   - Chat-with-numbers negatives (must NOT emit <calc>)
   Every <calc> command is verified by running the actual s3-cas-headroom C evaluator.

2. datasets/stage3_tool_train/train_step1_merged.jsonl
   - Filters dead tools out of train_v1.jsonl & train_calc2_ext.jsonl
   - Merges & shuffles with train_step1_router.jsonl
"""

from __future__ import annotations

import ctypes
import json
import random
import re
import subprocess
from pathlib import Path

import sentencepiece as spm

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "calc/infer_stage3_chat/src"
MATH_LAYOUT_HOST_C = REPO_ROOT / "tests/stage3_math_layout_host.c"
DYLIB_PATH = REPO_ROOT / "build/libstage3_calc_eval.dylib"
TOKENIZER_PATH = REPO_ROOT / "datasets/stage3_tok_v1/tok_v1.model"

TRAIN_V1_PATH = REPO_ROOT / "datasets/stage3_tool_train/train_v1.jsonl"
CALC2_EXT_PATH = REPO_ROOT / "datasets/stage3_tool_train/train_calc2_ext.jsonl"
TEST_V4_PATH = REPO_ROOT / "golden/stage3_toolset/test_v4.jsonl"
ROUTER_OUT_PATH = REPO_ROOT / "datasets/stage3_tool_train/train_step1_router.jsonl"
MERGED_OUT_PATH = REPO_ROOT / "datasets/stage3_tool_train/train_step1_merged.jsonl"

SEED = 20261205
MAX_TOKENS_PER_ROW = 60

DEAD_TOOLS = frozenset({
    "conv", "convert", "molar", "tri", "lu", "qr", "diag", "orth",
    "pfac", "phi", "modpow", "invmod", "isprime", "gcd", "lcm",
    "linreg", "mean", "var", "sd",
})
DEAD_CATEGORIES = frozenset({
    "fact_question", "convert_word", "cas_molar", "cas_pfac", "cas_phi",
})
DEAD_PREFIXES = tuple(f"{t} " for t in DEAD_TOOLS)

DROP_OVER_V1 = {
    "system_word": 3,
    "quadratic_word": 4,
    "evaluate_word": 4,
    "distractor_word": 3,
    "linear_word": 2,
    "chat": 2,
    "followup": 2,
}
CALC2_OVERSAMPLE = 4
ROUTER_OVERSAMPLE = 2


def load_c_eval() -> ctypes.CDLL:
    DYLIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            "clang", "-shared", "-fPIC", "-O2",
            f"-I{SRC_DIR}",
            str(SRC_DIR / "stage3_calc_eval.c"),
            str(SRC_DIR / "stage3_cas.c"),
            str(MATH_LAYOUT_HOST_C),
            "-o", str(DYLIB_PATH),
        ],
        check=False,
        capture_output=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile C CAS evaluator: {res.stderr.decode()}")
    lib = ctypes.CDLL(str(DYLIB_PATH))
    lib.stage3_eval_calc_text.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint8]
    lib.stage3_eval_calc_text.restype = ctypes.c_bool
    return lib


def eval_c(lib: ctypes.CDLL, cmd: str) -> str | None:
    buf = ctypes.create_string_buffer(256)
    ok = lib.stage3_eval_calc_text(cmd.encode("utf-8"), buf, 255)
    if not ok:
        return None
    out = buf.value.decode("utf-8", errors="replace").strip()
    if not out or out.startswith("error") or out.startswith("unknown"):
        return None
    return out


def make_row(
    row_id: str,
    category: str,
    user_text: str,
    bot_text: str,
    behavior: str,
    calls: list[dict[str, str]],
    result_text: str = "",
) -> dict:
    return {
        "id": row_id,
        "split": "train_step1_router",
        "source": "generated_step1_c",
        "category": category,
        "style": "ste",
        "turns": [
            {"role": "user", "text": user_text},
            {"role": "bot", "text": bot_text},
        ],
        "gold": {
            "behavior": behavior,
            "calls": calls,
            "result_text": result_text,
            "path": "model",
        },
    }


def load_test_prompts() -> set[str]:
    if not TEST_V4_PATH.is_file():
        return set()
    prompts: set[str] = set()
    for line in TEST_V4_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for turn in row.get("turns") or []:
            if turn.get("role") == "user":
                prompts.add(" ".join(turn.get("text", "").lower().split()))
    return prompts


def generate_router_examples(lib: ctypes.CDLL, sp: spm.SentencePieceProcessor) -> list[dict]:
    rng = random.Random(SEED)
    test_prompts = load_test_prompts()
    rows: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()

    def try_add_tool(cat: str, user_text: str, cmd: str, tool_name: str, with_step: bool = False) -> None:
        norm_u = " ".join(user_text.lower().split())
        if norm_u in test_prompts:
            return
        actual_cmd = f"step {cmd}" if with_step else cmd
        out = eval_c(lib, actual_cmd)
        if out is None:
            return
        bot_text = f"<calc>{actual_cmd}</calc>{out}"
        # Keep within 64-token context window
        tok_len = len(sp.encode(user_text, out_type=int)) + len(sp.encode(bot_text, out_type=int)) + 4
        if tok_len > MAX_TOKENS_PER_ROW:
            return
        key = (norm_u, actual_cmd)
        if key in seen_pairs:
            return
        seen_pairs.add(key)
        rows.append(
            make_row(
                f"step1-{len(rows):05d}",
                cat,
                user_text,
                bot_text,
                "tool",
                [{"tool": tool_name, "code": actual_cmd}],
                out,
            )
        )

    def try_add_non_tool(cat: str, user_text: str, bot_text: str, behavior: str) -> None:
        norm_u = " ".join(user_text.lower().split())
        if norm_u in test_prompts:
            return
        tok_len = len(sp.encode(user_text, out_type=int)) + len(sp.encode(bot_text, out_type=int)) + 4
        if tok_len > MAX_TOKENS_PER_ROW:
            return
        key = (norm_u, bot_text)
        if key in seen_pairs:
            return
        seen_pairs.add(key)
        rows.append(make_row(f"step1-{len(rows):05d}", cat, user_text, bot_text, behavior, [], ""))

    # 1. Derivatives (contrastive against fac/int/raw trig)
    diff_phrasings = [
        "differentiate {e}",
        "find derivative of {e}",
        "derivative of {e}",
        "d/dx {e}",
        "compute d/dx of {e}",
    ]
    for _ in range(90):
        a = rng.randint(1, 6)
        b = rng.randint(1, 7)
        c = rng.randint(1, 9)
        p = rng.choice([2, 3, 4, 5])
        q = rng.choice([1, 2, 3])
        expr = rng.choice([
            f"x^{p}-{a}x^{q}+{c}x",
            f"{a}x^{p}+{b}x-{c}",
            f"sin({a}x)",
            f"cos({a}x)",
            f"e^({a}x)",
            f"ln({a}x+{b})",
            f"x*e^({a}x)",
            f"sqrt(x^2+{a})",
        ])
        ph = rng.choice(diff_phrasings).format(e=expr)
        try_add_tool("step1_diff", ph, f"diff {expr}", "diff", with_step=(rng.random() < 0.12))

    # 2. Integrals (indefinite + definite)
    int_phrasings = [
        "integrate {e}",
        "find integral of {e}",
        "antiderivative of {e}",
        "compute integral of {e}",
    ]
    for _ in range(90):
        a = rng.randint(1, 6)
        b = rng.randint(1, 6)
        expr = rng.choice([
            f"x*cos({a}x)",
            f"x*sin({a}x)",
            f"x*e^(-{a}x)",
            f"1/(x^2+{a*a})",
            f"1/(x+{a})",
            f"e^({a}x)",
            f"{b}x^2+{a}x",
            f"sin({a}x)",
        ])
        ph = rng.choice(int_phrasings).format(e=expr)
        try_add_tool("step1_int", ph, f"int {expr}", "int", with_step=(rng.random() < 0.12))

    # 3. Partial fractions (fix pf -> f drop)
    pf_phrasings = [
        "partial fractions of {e}",
        "partial fraction decomposition of {e}",
        "decompose {e} into partial fractions",
        "pf {e}",
    ]
    for _ in range(60):
        a = rng.randint(1, 9)
        b = rng.randint(1, 9)
        while a == b:
            b = rng.randint(1, 9)
        expr = rng.choice([
            f"1/(x^2-{a*a})",
            f"1/((x-{a})(x+{b}))",
            f"{a}/(x^2-{b*b})",
        ])
        try_add_tool("step1_pf", rng.choice(pf_phrasings).format(e=expr), f"pf {expr}", "pf")

    # 4. Factor & Expand
    for _ in range(60):
        r1 = rng.randint(1, 6)
        r2 = rng.randint(1, 6)
        b = r1 + r2
        c = r1 * r2
        expr = f"x^2-{b}x+{c}"
        try_add_tool(
            "step1_factor",
            rng.choice([f"factor {expr}", f"factorize {expr}", f"find factors of {expr}"]),
            f"factor {expr}",
            "factor",
        )
        exp_e = f"(x-{r1})(x+{r2})"
        try_add_tool(
            "step1_expand",
            rng.choice([f"expand {exp_e}", f"multiply out {exp_e}"]),
            f"expand {exp_e}",
            "expand",
        )

    # 5. Limits & Series
    for _ in range(60):
        a = rng.randint(2, 9)
        try_add_tool(
            "step1_lim",
            rng.choice([f"limit of sin({a}x)/x as x->0", f"lim sin({a}x)/x as x approaches 0"]),
            f"lim sin({a}x)/x,0",
            "lim",
        )
        try_add_tool(
            "step1_lim",
            f"limit of (x^2-{a*a})/(x-{a}) as x->{a}",
            f"lim (x^2-{a*a})/(x-{a}),{a}",
            "lim",
        )
        deg = rng.choice([3, 4, 5])
        fn = rng.choice(["sin(x)", "cos(x)", "e^x", "ln(1+x)"])
        try_add_tool(
            "step1_series",
            rng.choice([
                f"taylor series of {fn} to degree {deg}",
                f"maclaurin series of {fn} to degree {deg}",
            ]),
            f"series {fn},{deg}",
            "series",
        )

    # 6. Solve (linear, quadratic, inequalities, systems) & ODEs
    for _ in range(90):
        a = rng.randint(2, 9)
        b = rng.randint(1, 15)
        c = rng.randint(5, 30)
        try_add_tool("step1_solve", f"solve {a}x-{b}={c}", f"solve {a}x-{b}={c}", "solve")
        try_add_tool("step1_solve", f"solve -{a}x<={c}", f"solve -{a}x<={c}", "solve")
        k1 = rng.randint(1, 5)
        k2 = rng.randint(1, 5)
        rhs1 = rng.randint(2, 12)
        rhs2 = rng.randint(1, 9)
        try_add_tool(
            "step1_solve_sys",
            f"solve {k1}x+y={rhs1}; x-{k2}y={rhs2}",
            f"solve {k1}x+y={rhs1};x-{k2}y={rhs2}",
            "solve",
        )
        w = rng.randint(2, 6)
        try_add_tool(
            "step1_ode",
            rng.choice([
                f"solve ode y'+{a}y=0",
                f"solve differential equation y'+{a}y=0",
                f"solve ode y'+{a}y={b}",
            ]),
            f"ode y'+{a}y=0" if rng.random() < 0.6 else f"ode y'+{a}y={b}",
            "ode",
        )
        try_add_tool(
            "step1_ode",
            rng.choice([
                f"solve ode y''+{w*w}y=0",
                f"solve differential equation y''+{w*w}y=0",
            ]),
            f"ode y''+{w*w}y=0",
            "ode",
        )

    # 7. Contrastive LinAlg (det vs charpoly vs trace vs inv vs rref vs linsolve vs rank vs eig; cross vs dot vs proj vs norm)
    for _ in range(110):
        m = [[rng.randint(-4, 6) for _ in range(2)] for _ in range(2)]
        ms = f"[[{m[0][0]},{m[0][1]}],[{m[1][0]},{m[1][1]}]]"
        op_choice = rng.choice([
            ("det", [f"determinant of {ms}", f"find det of {ms}"]),
            ("charpoly", [f"characteristic polynomial of {ms}", f"charpoly of {ms}"]),
            ("trace", [f"trace of {ms}", f"find trace of {ms}"]),
            ("inv", [f"inverse of {ms}", f"invert {ms}"]),
            ("trans", [f"transpose of {ms}"]),
            ("rref", [f"rref of {ms}", f"row reduce {ms}"]),
            ("rank", [f"rank of {ms}"]),
            ("eig", [f"eigenvalues of [[{rng.randint(1,6)},0],[0,{rng.randint(1,6)}]]"]),
        ])
        op, prompts = op_choice
        if op == "eig":
            p_txt = prompts[0]
            mat_eig = p_txt.split("of ")[1]
            try_add_tool("step1_linalg", p_txt, f"eig {mat_eig}", "eig")
        else:
            try_add_tool("step1_linalg", rng.choice(prompts), f"{op} {ms}", op)

        # 3-vector dot vs cross vs norm vs proj
        u = f"[[{rng.randint(-3,4)},{rng.randint(-3,4)},{rng.randint(-3,4)}]]"
        v = f"[[{rng.randint(-3,4)},{rng.randint(-3,4)},{rng.randint(-3,4)}]]"
        vec_op = rng.choice([
            ("cross", f"cross product of {u},{v}", f"cross {u},{v}"),
            ("dot", f"dot product of {u},{v}", f"dot {u},{v}"),
            ("proj", f"project {u} onto {v}", f"proj {u},{v}"),
            ("norm", f"norm of {u}", f"norm {u}"),
        ])
        try_add_tool("step1_vec", vec_op[1], vec_op[2], vec_op[0])

    # 8. Multi-step `&` chaining (`ans`)
    for _ in range(120):
        a = rng.randint(1, 4)
        b = rng.randint(1, 6)
        r = rng.randint(1, 5)
        k = rng.randint(1, 5)
        # Critical points: diff poly & solve ans=0
        poly2 = f"{a}x^2-{2*a*r}x+{b}"
        try_add_tool(
            "step1_chain",
            rng.choice([
                f"find critical points of {poly2}",
                f"where is the derivative of {poly2} equal to 0",
                f"differentiate {poly2} and solve for 0",
            ]),
            f"diff {poly2} & solve ans=0",
            "chain",
        )
        # Slope at point: diff expr & at ans,x=k
        try_add_tool(
            "step1_chain",
            rng.choice([
                f"find slope of {poly2} at x={k}",
                f"derivative of x^3+{a}x at x={k}",
            ]),
            f"diff {poly2} & at ans,x={k}",
            "chain",
        )
        # Expand then factor
        c1, c2 = rng.randint(1, 5), rng.randint(1, 5)
        try_add_tool(
            "step1_chain",
            f"expand (x+{c1})(x-{c2}) and factor",
            f"expand (x+{c1})(x-{c2}) & factor ans",
            "chain",
        )

    # 9. Clean refusals for removed tools (conv, molar, tri, lu, qr, diag, orth)
    removed_prompts = [
        ("step1_refuse_removed", "convert 50 miles to km"),
        ("step1_refuse_removed", "convert 25 celsius to fahrenheit"),
        ("step1_refuse_removed", "molar mass of MgCl2"),
        ("step1_refuse_removed", "molar mass of H2O"),
        ("step1_refuse_removed", "solve right triangle legs 6 and 8"),
        ("step1_refuse_removed", "LU factorization of [[3,6],[2,5]]"),
        ("step1_refuse_removed", "QR factorization of [[1,1],[0,1]]"),
        ("step1_refuse_removed", "diagonalize [[2,1],[1,2]]"),
        ("step1_refuse_removed", "Gram-Schmidt basis of [[1,1],[0,1]]"),
        ("step1_refuse_removed", "prime factorization of 360"),
    ]
    for cat, p in removed_prompts:
        try_add_non_tool(cat, p, "That tool is not installed in this build.", "refuse")

    # 10. Hard chat-with-numbers negatives (must NOT emit <calc>)
    chat_negatives = [
        ("step1_chat_neg", "i bought 5 apples and 3 oranges, just chatting", "Sounds like a good snack."),
        ("step1_chat_neg", "my bus is route 42 at 3 pm", "Got it."),
        ("step1_chat_neg", "room 204 has 3 windows", "Okay."),
        ("step1_chat_neg", "i read 12 pages yesterday and 8 today, just talking", "Nice reading progress."),
        ("step1_chat_neg", "there are 4 cats and 2 dogs in my house", "That sounds lively."),
        ("step1_chat_neg", "hello, how are you?", "Hi. Ask me a math question."),
        ("step1_chat_neg", "thanks for the help", "You are welcome."),
    ]
    for cat, p, ans in chat_negatives:
        try_add_non_tool(cat, p, ans, "chat")

    ROUTER_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ROUTER_OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def has_dead_tool(row: dict) -> bool:
    if row.get("category", "") in DEAD_CATEGORIES:
        return True
    for call in (row.get("gold") or {}).get("calls") or []:
        tool = str(call.get("tool", "")).strip().lower()
        code = str(call.get("code", "")).strip().lower()
        if tool in DEAD_TOOLS or code.startswith(DEAD_PREFIXES):
            return True
    return False


def merge_step1_dataset(router_rows: list[dict], sp: spm.SentencePieceProcessor) -> tuple[int, int, int, int]:
    kept_v1: list[str] = []
    dropped_v1 = 0
    for line in TRAIN_V1_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if has_dead_tool(row):
            dropped_v1 += 1
            continue
        mult = DROP_OVER_V1.get(row.get("category", ""), 1)
        kept_v1.extend([line.strip()] * mult)

    kept_calc2: list[str] = []
    dropped_calc2 = 0
    for line in CALC2_EXT_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if has_dead_tool(row):
            dropped_calc2 += 1
            continue
        kept_calc2.append(line.strip())

    router_lines = [json.dumps(r, ensure_ascii=False) for r in router_rows]
    merged = kept_v1 + kept_calc2 * CALC2_OVERSAMPLE + router_lines * ROUTER_OVERSAMPLE
    rng = random.Random(SEED)
    rng.shuffle(merged)
    MERGED_OUT_PATH.write_text("\n".join(merged) + "\n", encoding="utf-8")

    # Compute allowed tokens in <calc>...</calc> spans
    calc_re = re.compile(r"<calc>([^<]*)</calc>")
    allowed: set[int] = set()
    for line in router_lines + kept_calc2:
        for m in calc_re.finditer(line):
            expr = m.group(1)
            for tid in sp.encode(f"<calc>{expr}</calc>", out_type=int):
                if tid != 6:
                    allowed.add(int(tid))
            for tid in sp.encode(expr, out_type=int):
                allowed.add(int(tid))
    print(f"Dropped dead rows: train_v1={dropped_v1}, train_calc2_ext={dropped_calc2}")
    print(f"Merged counts: kept_v1={len(kept_v1)}, calc2={CALC2_OVERSAMPLE}x{len(kept_calc2)}, "
          f"router={ROUTER_OVERSAMPLE}x{len(router_lines)} -> total={len(merged)}")
    print(f"Step1 calc token count: {len(allowed)}")
    return len(kept_v1), len(kept_calc2), len(router_lines), len(merged)


def main() -> None:
    lib = load_c_eval()
    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH))
    router_rows = generate_router_examples(lib, sp)
    print(f"Generated {len(router_rows)} CAS-verified router examples -> {ROUTER_OUT_PATH}")
    merge_step1_dataset(router_rows, sp)


if __name__ == "__main__":
    main()

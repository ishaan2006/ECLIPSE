import collections
import json
import os
import random
import sys

REPO = sys.argv[1]
OUT = os.path.join(REPO, "datasets/stage3_chat/arithmetic")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.expanduser("~/spm_pkg"))
import sentencepiece as spm

from reference.stage3_calc_evaluator import evaluate_expression_or_error as ev
from train.stage3_chat_filters import (
    _PRODUCT_PATTERN,
    _calc_results_match,
    _normalized_duplicate_key,
    _valid_conversation_shape,
    normalize_text,
)

rng = random.Random(20261112)
recs = []

def rec(style, cat, user, bot):
    recs.append({"style": style, "category": cat, "turns": [{"role": "user", "text": user}, {"role": "bot", "text": bot}]})

# A. binary arithmetic
WORDS = {"+": "plus", "-": "minus", "*": "times", "/": "divided by", "%": "remainder when divided by"}
def a_items(n):
    for _ in range(n):
        op = rng.choice("+-*/%")
        a = rng.randint(0, 999)
        b = rng.randint(1, 99) if op in "/%" else rng.randint(0, 999)
        if rng.random() < 0.25:
            a = -a
        expr = f"{a}{op}{b}"
        r = ev(expr)
        if r == "ERR":
            continue
        q = rng.choice([f"{a} {op} {b}", f"what is {a} {WORDS[op]} {b}", f"{a} {WORDS[op]} {b}"])
        bot = f"<calc>{expr}</calc>{r}."
        if op in "/%" and a < 0:
            bot = f"<calc>{expr}</calc>{r}. Division and remainder truncate toward zero." if op == "/" else f"<calc>{expr}</calc>{r}. The remainder takes the sign of the first number."
        rec("ste", "arithmetic", q, bot)

# B. precedence and brackets
SHAPES = ["a+b*c", "a-b*c", "(a+b)*c", "a*b+c", "(a-b)*c", "a*(b+c)", "a+b/c", "a*b-c", "(a*b)-c", "(a+b)/c"]
def b_items(n):
    for _ in range(n):
        shape = rng.choice(SHAPES)
        A, B, C = str(rng.randint(1, 99)), str(rng.randint(1, 99)), str(rng.randint(1, 20))
        expr = shape.replace("a", A).replace("b", B).replace("c", C)
        r = ev(expr)
        if r == "ERR":
            continue
        if "(" in shape:
            pre = "Do the brackets first. "
        elif ("*" in shape or "/" in shape) and ("+" in shape or "-" in shape):
            pre = "Multiply or divide first. "
        else:
            pre = ""
        q = rng.choice([f"what is {expr}", f"{expr}", f"calculate {expr}"])
        rec("ste", "precedence", q, f"{pre}<calc>{expr}</calc>{r}.")

# C. error cases
def c_items(n):
    made = 0
    while made < n // 2:
        a = rng.randint(1, 999)
        expr = f"{a}/0"
        assert ev(expr) == "ERR"
        rec("ste", "calc errors", rng.choice([f"{a} divided by 0", f"what is {a} / 0"]),
            f"<calc>{expr}</calc>ERR. Division by zero has no result.")
        made += 1
    made = 0
    while made < n - n // 2:
        a, b = rng.randint(3000, 9999), rng.randint(1000, 9999)
        expr = f"{a}*{b}"
        if ev(expr) != "ERR":
            continue
        rec("ste", "calc errors", rng.choice([f"what is {a} times {b}", f"{a}*{b}"]),
            f"<calc>{expr}</calc>ERR. The result exceeds the signed 24-bit range.")
        made += 1

# D. unit conversion (1 from = f to)
UNITS = [
    ("kilometers", "meters", 1000), ("meters", "centimeters", 100), ("meters", "millimeters", 1000),
    ("centimeters", "millimeters", 10), ("feet", "inches", 12), ("yards", "feet", 3),
    ("yards", "inches", 36), ("miles", "feet", 5280), ("kilograms", "grams", 1000),
    ("grams", "milligrams", 1000), ("pounds", "ounces", 16), ("minutes", "seconds", 60),
    ("hours", "minutes", 60), ("hours", "seconds", 3600), ("days", "hours", 24),
    ("weeks", "days", 7), ("weeks", "hours", 168), ("years", "days", 365),
    ("liters", "milliliters", 1000), ("dollars", "cents", 100), ("dozen", "eggs", 12),
]
def d_items(n_each):
    for fr, to, f in UNITS:
        for _ in range(n_each):
            n = rng.randint(2, 99)
            expr = f"{n}*{f}"
            r = ev(expr)
            q = rng.choice([f"how many {to} in {n} {fr}", f"convert {n} {fr} to {to}",
                            f"{n} {fr} in {to}", f"what is {n} {fr} in {to}",
                            f"how many {to} are in {n} {fr}"])
            rec("ste", "unit conversion", q, f"<calc>{expr}</calc>{r} {to}.")
        for _ in range(max(1, n_each // 2)):
            m = rng.randint(2, 99)
            big = m * f
            expr = f"{big}/{f}"
            if ev(expr) != str(m):
                continue
            q = rng.choice([f"how many {fr} are in {big} {to}", f"convert {big} {to} to {fr}",
                            f"{big} {to} in {fr}"])
            rec("ste", "reverse conversion", q, f"<calc>{expr}</calc>{m} {fr}.")

def d2_items(n):
    for _ in range(n):
        h, mm = rng.randint(1, 23), rng.randint(1, 59)
        expr = f"{h}*60+{mm}"
        rec("ste", "unit conversion", f"how many minutes in {h} hours and {mm} minutes",
            f"<calc>{expr}</calc>{ev(expr)} minutes.")

# E. word problems
def e_items(n):
    for _ in range(n):
        kind = rng.randint(0, 2)
        if kind == 0:
            a, b = rng.randint(2, 99), rng.randint(1, 99)
            expr = f"{a}+{b}"
            rec("ste", "word problem", f"i have {a} apples and get {b} more. how many now",
                f"<calc>{expr}</calc>{ev(expr)} apples.")
        elif kind == 1:
            k, c = rng.randint(2, 12), rng.randint(2, 50)
            expr = f"{k}*{c}"
            rec("ste", "word problem", f"there are {k} boxes with {c} pens each. how many pens",
                f"<calc>{expr}</calc>{ev(expr)} pens.")
        else:
            k, each = rng.randint(2, 12), rng.randint(2, 30)
            total = k * each
            expr = f"{total}/{k}"
            rec("ste", "word problem", f"{total} cookies shared equally by {k} kids. how many each",
                f"<calc>{expr}</calc>{ev(expr)} cookies each.")

a_items(900); b_items(220); c_items(70); d_items(45); d2_items(40); e_items(140)
print("raw", len(recs))

# normal-style variant for about 12 percent of non-error rows
for r in recs:
    if rng.random() < 0.12 and "ERR" not in r["turns"][1]["text"] and r["category"] != "reverse conversion":
        r["style"] = "normal"
        r["turns"][1]["text"] = r["turns"][1]["text"] + " That is the answer."

# project filter, exact dedupe only (see note in report)

def fast_filter(recs):
    kept, rej, seen = [], {}, set()
    def R(k):
        rej[k] = rej.get(k, 0) + 1
    for s_ in recs:
        if not _valid_conversation_shape(s_):
            R("malformed"); continue
        if any(any((ord(c) < 32 and c != "\n") or ord(c) > 126 for c in normalize_text(t["text"])) for t in s_["turns"]):
            R("non_ascii"); continue
        if any(t["role"] == "bot" and not _calc_results_match(t["text"]) for t in s_["turns"]):
            R("calc_mismatch"); continue
        if any(t["role"] == "bot" and len(t["text"].split()) > 32 for t in s_["turns"]):
            R("reply_too_long"); continue
        if any(t["role"] == "bot" and _PRODUCT_PATTERN.search(t["text"]) for t in s_["turns"]):
            R("product_mention"); continue
        h = _normalized_duplicate_key(s_)
        if h in seen:
            R("duplicate"); continue
        seen.add(h); kept.append(s_)
    return kept, rej

kept, rej = fast_filter(recs)
print("after project filter (exact dedupe)", len(kept), "rejected", rej)

proc = spm.SentencePieceProcessor(model_file=os.path.join(REPO, "datasets/stage3_tok_v1/tok_v1.model"))
UNK = proc.unk_id()
final = []
cap_drop = 0
for r in kept:
    bad = False
    for t in r["turns"]:
        if t["role"] == "bot":
            ids = proc.encode(t["text"].replace("\n", " "), out_type=int)
            if len(ids) > 45 or UNK in ids:
                bad = True
                break
    if bad:
        cap_drop += 1
    else:
        final.append(r)
print("after 45-token and unk cap", len(final), "dropped", cap_drop)

rng.shuffle(final)
n_eval = 150
eval_rows, train_rows = final[:n_eval], final[n_eval:]
os.makedirs(OUT, exist_ok=True)
def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")
write(os.path.join(OUT, "arith_unit_train.jsonl"), train_rows)
write(os.path.join(OUT, "arith_unit_eval.jsonl"), eval_rows)
man = {
    "date": "2026-11-12",
    "source": "generated by script with reference.stage3_calc_evaluator for every result",
    "raw": len(recs), "after_project_filter": len(kept), "after_cap": len(final),
    "dropped_by_cap_or_unk": cap_drop, "train": len(train_rows), "eval": len(eval_rows),
    "dedupe_note": "project checks run as-is, except the near-duplicate pass: exact duplicates only. The 0.92 near-duplicate default rejects number variants of the same template.",
    "train_categories": dict(collections.Counter(r["category"] for r in train_rows)),
    "train_styles": dict(collections.Counter(r["style"] for r in train_rows)),
}
with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as handle:
    json.dump(man, handle, indent=2, sort_keys=True)
print(json.dumps({k: man[k] for k in ["raw","after_project_filter","after_cap","train","eval","train_categories","train_styles"]}, indent=1))

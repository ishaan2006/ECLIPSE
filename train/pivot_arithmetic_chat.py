import collections
import hashlib
import json
import os
import random
import shutil
import sys

REPO = sys.argv[1]
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.expanduser("~/spm_pkg"))
import sentencepiece as spm

from train.stage3_chat_filters import (
    _PRODUCT_PATTERN,
    _calc_results_match,
    _normalized_duplicate_key,
    _valid_conversation_shape,
    normalize_text,
)


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def dump(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
def has_calc(r):
    return any("<calc>" in t["text"] for t in r["turns"] if t["role"] == "bot")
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

AR = os.path.join(REPO, "datasets/stage3_chat/arithmetic")
ACTIVE = os.path.join(REPO, "datasets/stage3_chat/train/chat_train_45tok.jsonl")
EVAL45 = os.path.join(REPO, "datasets/stage3_chat/eval/all_eval_45tok.jsonl")
ARCH = os.path.join(REPO, "datasets/stage3_chat/archive/2026-11-12_non_arithmetic")

# 1. stratified eval re-split from the arithmetic pool
pool = load(os.path.join(AR, "arith_unit_train.jsonl")) + load(os.path.join(AR, "arith_unit_eval.jsonl"))
quota = {"arithmetic": 45, "unit conversion": 40, "reverse conversion": 25, "precedence": 15, "word problem": 10, "calc errors": 15}
rng = random.Random(20261112)
by = collections.defaultdict(list)
for r in pool:
    by[r["category"]].append(r)
eval_rows, train_rows = [], []
for cat, rows in by.items():
    rng.shuffle(rows)
    k = quota.get(cat, 0)
    eval_rows += rows[:k]
    train_rows += rows[k:]
assert len(eval_rows) == 150, len(eval_rows)
dump(os.path.join(AR, "arith_unit_eval.jsonl"), eval_rows)
dump(os.path.join(AR, "arith_unit_train.jsonl"), train_rows)
print("arith pool", len(pool), "train", len(train_rows), "eval", len(eval_rows))
print("eval categories", dict(collections.Counter(r["category"] for r in eval_rows)))

# 2. archive non-calc rows of the active 45-token set
active_before = load(ACTIVE)
sha_active_before = sha(ACTIVE)
sha_eval_before = sha(EVAL45)
os.makedirs(ARCH, exist_ok=True)
shutil.copyfile(ACTIVE, os.path.join(ARCH, "chat_train_45tok_before_arithmetic_pivot.jsonl"))
moved = [r for r in active_before if not has_calc(r)]
keep_calc = [r for r in active_before if has_calc(r)]
dump(os.path.join(ARCH, "moved_non_calc_rows.jsonl"), moved)

# 3. new active set = arithmetic train + existing calc rows, validated
combined_input = train_rows + keep_calc
kept, rej = fast_filter(combined_input)
proc = spm.SentencePieceProcessor(model_file=os.path.join(REPO, "datasets/stage3_tok_v1/tok_v1.model"))
final, capdrop = [], 0
for r in kept:
    bad = any(
        t["role"] == "bot" and (len(proc.encode(t["text"].replace("\n", " "), out_type=int)) > 45 or proc.unk_id() in proc.encode(t["text"].replace("\n", " "), out_type=int))
        for t in r["turns"])
    if bad:
        capdrop += 1
    else:
        final.append(r)
dump(ACTIVE, final)
print("active before", len(active_before), "moved non-calc", len(moved), "kept calc", len(keep_calc))
print("new active", len(final), "filter rejections", rej, "cap dropped", capdrop)

# 4. checks and manifests
print("eval45 unchanged", sha(EVAL45) == sha_eval_before)
readme = (
"Archived 2026-11-12 when the active Stage 3 training set was pivoted to arithmetic and unit conversion.\n"
f"moved_non_calc_rows.jsonl: {len(moved)} rows from chat_train_45tok.jsonl that contain no <calc> (greetings, facts, stories, recall, style, unknown-answer).\n"
"chat_train_45tok_before_arithmetic_pivot.jsonl: full 428-row active set before the pivot. Copy it back to train/chat_train_45tok.jsonl to restore.\n"
)
with open(os.path.join(ARCH, "README.txt"), "w", encoding="utf-8") as handle:
    handle.write(readme)
man = {
 "date": "2026-11-12",
 "change": "active 45-token training set pivoted to arithmetic and unit conversion",
 "rows_before": len(active_before), "rows_after": len(final),
 "arithmetic_train_rows": len(train_rows), "existing_calc_rows_kept": len(keep_calc),
 "moved_to_archive": len(moved), "filter_rejections": rej, "cap_dropped": capdrop,
 "sha256_before": sha_active_before, "sha256_after": sha(ACTIVE),
 "eval45_unchanged": sha(EVAL45) == sha_eval_before,
 "arithmetic_eval_file": "datasets/stage3_chat/arithmetic/arith_unit_eval.jsonl (150, stratified, held out)",
}
with open(os.path.join(REPO, "datasets/stage3_chat/train/arithmetic_pivot_2026-11-12.json"), "w", encoding="utf-8") as handle:
    json.dump(man, handle, indent=2, sort_keys=True)
print(json.dumps({k: man[k] for k in ["rows_before","rows_after","arithmetic_train_rows","existing_calc_rows_kept","moved_to_archive","eval45_unchanged"]}, indent=1))

import collections
import json
import os
import random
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

ACTIVE = os.path.join(REPO, "datasets/stage3_chat/train/chat_train_45tok.jsonl")
TARGET_NORMAL = 0.15
OPENERS = ["Sure.", "Good question.", "Here you go.", "Sure, here is the answer.", "Okay."]
CLOSERS = ["Hope that helps.", "Let me know if you need more.", "That should help."]
rng = random.Random(20261113)

def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def dump(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")

rows = load(ACTIVE)
print("before: total", len(rows), "normal", sum(r["style"] == "normal" for r in rows),
      "share", round(sum(r["style"] == "normal" for r in rows) / len(rows), 3))

def bot_index(r):
    return [i for i, t in enumerate(r["turns"]) if t["role"] == "bot"][-1]

def strip_old(text):
    return text.replace(" That is the answer.", "")

def make_normal(text):
    body = strip_old(text)
    op = rng.choice(OPENERS)
    cl = rng.choice(CLOSERS) if rng.random() < 0.5 else ""
    return (op + " " + body + (" " + cl if cl else "")).strip()

# 1. rewrite existing normal rows
for r in rows:
    if r["style"] == "normal":
        i = bot_index(r)
        r["turns"][i]["text"] = make_normal(r["turns"][i]["text"])

# 2. convert STE rows that have a calc result (not errors) until normal share hits target
n_normal = sum(r["style"] == "normal" for r in rows)
need = round(TARGET_NORMAL * len(rows)) - n_normal
cands = [r for r in rows if r["style"] == "ste" and "ERR" not in r["turns"][bot_index(r)]["text"]]
rng.shuffle(cands)
for r in cands[:max(0, need)]:
    r["style"] = "normal"
    i = bot_index(r)
    r["turns"][i]["text"] = make_normal(r["turns"][i]["text"])

# 3. validate: shape, ascii, calc, product, exact dedupe, 32 words, 45 tokens, unk
proc = spm.SentencePieceProcessor(model_file=os.path.join(REPO, "datasets/stage3_tok_v1/tok_v1.model"))
kept, seen, rej = [], set(), collections.Counter()
for r in rows:
    if not _valid_conversation_shape(r):
        rej["malformed"] += 1; continue
    if any(any((ord(c) < 32 and c != "\n") or ord(c) > 126 for c in normalize_text(t["text"])) for t in r["turns"]):
        rej["non_ascii"] += 1; continue
    if any(t["role"] == "bot" and not _calc_results_match(t["text"]) for t in r["turns"]):
        rej["calc_mismatch"] += 1; continue
    if any(t["role"] == "bot" and len(t["text"].split()) > 32 for t in r["turns"]):
        rej["reply_too_long"] += 1; continue
    if any(t["role"] == "bot" and _PRODUCT_PATTERN.search(t["text"]) for t in r["turns"]):
        rej["product"] += 1; continue
    if any(t["role"] == "bot" and (len(proc.encode(t["text"].replace("\n"," "), out_type=int)) > 45 or proc.unk_id() in proc.encode(t["text"].replace("\n"," "), out_type=int)) for t in r["turns"]):
        rej["token_cap_or_unk"] += 1; continue
    h = _normalized_duplicate_key(r)
    if h in seen:
        rej["duplicate"] += 1; continue
    seen.add(h); kept.append(r)

print("after: total", len(kept), "normal", sum(r["style"] == "normal" for r in kept),
      "share", round(sum(r["style"] == "normal" for r in kept) / len(kept), 3), "rejected", dict(rej))
print("sample normal:")
for r in [x for x in kept if x["style"] == "normal"][:4]:
    print("  U:", r["turns"][0]["text"], "| B:", r["turns"][bot_index(r)]["text"])
print("sample ste:")
for r in [x for x in kept if x["style"] == "ste"][:2]:
    print("  U:", r["turns"][0]["text"], "| B:", r["turns"][bot_index(r)]["text"])
if "--write" in sys.argv:
    dump(ACTIVE, kept)
    print("written")

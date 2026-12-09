"""E045: deterministic synthetic arithmetic chat rows with varied operand digit lengths [host].

Writes only under datasets/stage3_chat/digit_length/ (gitignored). Every result comes from
reference/stage3_calc_evaluator.py. No API calls. Rows use the existing chat row format.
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

import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reference.stage3_calc_evaluator import evaluate_expression_or_error
from train.stage3_chat_filters import (
    _PRODUCT_PATTERN,
    _calc_results_match,
    _valid_conversation_shape,
    normalize_text,
)

# DUPLICATE_OF: train/generate_arithmetic_chat.py:WORDS (that file runs at import time, so it cannot be imported)
OPERATOR_WORDS = {"+": "plus", "-": "minus", "*": "times", "/": "divided by", "%": "remainder when divided by"}
UNIT_FACTORS = [("kilometers", "meters", 1000), ("feet", "inches", 12), ("hours", "minutes", 60),
                ("days", "hours", 24), ("dollars", "cents", 100), ("minutes", "seconds", 60)]
MAXIMUM_REPLY_TOKENS = 45


def draw_operand_with_exact_digit_count(rng: random.Random, digit_count: int) -> int:
    if not 1 <= digit_count <= 7:
        raise ValueError(f"digit_count must be 1..7, got {digit_count}")
    low = 0 if digit_count == 1 else 10 ** (digit_count - 1)
    return rng.randint(low, 10 ** digit_count - 1)


def build_row(category: str, user_text: str, bot_text: str) -> dict:
    return {"style": "ste", "category": category,
            "turns": [{"role": "user", "text": user_text}, {"role": "bot", "text": bot_text}]}


def generate_candidate_rows(rng: random.Random, count_per_family: int) -> list[dict]:
    rows = []
    for _ in range(count_per_family):  # binary arithmetic, each operand's digit count drawn independently
        op = rng.choice("+-*/%")
        a = draw_operand_with_exact_digit_count(rng, rng.randint(1, 6))
        if op in "/%":
            b = max(1, draw_operand_with_exact_digit_count(rng, rng.randint(1, 3)))
        else:
            b = draw_operand_with_exact_digit_count(rng, rng.randint(1, 6))
        if rng.random() < 0.25:
            a = -a
        expr = f"{a}{op}{b}"
        result = evaluate_expression_or_error(expr)
        if result == "ERR" and rng.random() > 0.05:
            continue
        question = rng.choice([f"{a} {op} {b}", f"what is {a} {OPERATOR_WORDS[op]} {b}", f"{a} {OPERATOR_WORDS[op]} {b}"])
        bot = f"<calc>{expr}</calc>{result}."
        if result == "ERR":
            bot = f"<calc>{expr}</calc>ERR. The result exceeds the signed 24-bit range."
        rows.append(build_row("arithmetic", question, bot))
    for _ in range(count_per_family // 3):  # precedence with varied lengths
        shape = rng.choice(["a+b*c", "a-b*c", "(a+b)*c", "a*b+c", "(a-b)*c", "a*(b+c)", "(a*b)-c"])
        values = [str(draw_operand_with_exact_digit_count(rng, rng.randint(1, 4))) for _ in range(3)]
        expr = shape.replace("a", values[0]).replace("b", values[1]).replace("c", values[2])
        result = evaluate_expression_or_error(expr)
        if result == "ERR":
            continue
        prefix = "Do the brackets first. " if "(" in shape else "Multiply or divide first. "
        rows.append(build_row("precedence", rng.choice([f"what is {expr}", f"{expr}", f"calculate {expr}"]),
                              f"{prefix}<calc>{expr}</calc>{result}."))
    for _ in range(count_per_family // 3):  # unit conversion with 1..5 digit amounts
        from_unit, to_unit, factor = rng.choice(UNIT_FACTORS)
        amount = max(1, draw_operand_with_exact_digit_count(rng, rng.randint(1, 5)))
        expr = f"{amount}*{factor}"
        result = evaluate_expression_or_error(expr)
        if result == "ERR":
            continue
        question = rng.choice([f"how many {to_unit} in {amount} {from_unit}", f"convert {amount} {from_unit} to {to_unit}"])
        rows.append(build_row("unit conversion", question, f"<calc>{expr}</calc>{result} {to_unit}."))
    return rows


def validate_rows(rows: list[dict], processor, forbidden_user_texts: set[str]) -> tuple[list[dict], Counter]:
    kept, rejected, seen = [], Counter(), set()
    for row in rows:
        bot_text = row["turns"][1]["text"]
        user_text = row["turns"][0]["text"]
        if not _valid_conversation_shape(row):
            rejected["malformed"] += 1
        elif not _calc_results_match(bot_text):
            rejected["calc_mismatch"] += 1
        elif _PRODUCT_PATTERN.search(bot_text):
            rejected["product_mention"] += 1
        elif any(ord(c) < 32 or ord(c) > 126 for c in normalize_text(user_text + bot_text)):
            rejected["non_ascii"] += 1
        elif user_text in forbidden_user_texts:
            rejected["overlaps_existing_prompt"] += 1
        elif user_text in seen:
            rejected["duplicate"] += 1
        else:
            ids = processor.encode(bot_text, out_type=int)
            if len(ids) > MAXIMUM_REPLY_TOKENS or processor.unk_id() in ids:
                rejected["over_45_tokens_or_unk"] += 1
            else:
                seen.add(user_text)
                kept.append(row)
    return kept, rejected


def write_jsonl(path: Path, rows: list[dict]) -> str:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-count-per-family", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20261113)
    args = parser.parse_args()
    out_dir = ROOT / "datasets/stage3_chat/digit_length"
    out_dir.mkdir(parents=True, exist_ok=True)
    processor = spm.SentencePieceProcessor(model_file=str(ROOT / "datasets/stage3_tok_v1/tok_v1.model"))
    active_path = ROOT / "datasets/stage3_chat/train/chat_train_45tok.jsonl"
    existing_user_texts = {json.loads(line)["turns"][0]["text"] for line in active_path.open() if line.strip()}
    train_rows, train_rej = validate_rows(
        generate_candidate_rows(random.Random(args.seed), args.train_count_per_family), processor, existing_user_texts)
    digit_hist = Counter(len(tok.lstrip("-")) for r in train_rows
                         for tok in re.findall(r"-?\d+", r["turns"][1]["text"].split("</calc>")[0]))
    manifest = {
        "seed": args.seed,
        "train_synthetic_rows": len(train_rows), "train_rejections": dict(train_rej),
        "train_categories": dict(Counter(r["category"] for r in train_rows)),
        "operand_digit_length_histogram_in_calc": dict(sorted(digit_hist.items())),
        "synthetic_train_sha256": write_jsonl(out_dir / "E045_varied_digit_length_train.jsonl", train_rows),
        "active_training_file_sha256_unmodified": hashlib.sha256(active_path.read_bytes()).hexdigest(),
    }
    (out_dir / "E045_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

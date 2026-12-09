#!/usr/bin/env python3
"""tools/prep_stage3_fast_retrain.py - Merge tool + Calc II data and compute calc_allowed_tokens."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import sentencepiece as spm

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_V1_PATH = REPO_ROOT / "datasets/stage3_tool_train/train_v1.jsonl"
CALC2_EXT_PATH = REPO_ROOT / "datasets/stage3_tool_train/train_calc2_ext.jsonl"
MERGED_OUT_PATH = REPO_ROOT / "datasets/stage3_tool_train/train_v2_merged.jsonl"
TOKENIZER_MODEL_PATH = REPO_ROOT / "datasets/stage3_tok_v1/tok_v1.model"

SEED = 20261202
CALC2_OVERSAMPLE = 6
WORD_OVERSAMPLE = {
    "system_word": 3,
    "quadratic_word": 4,
    "evaluate_word": 4,
    "distractor_word": 3,
    "linear_word": 2,
    "chat": 2,
    "followup": 2,
}
DROP_CATEGORIES = {"fact_question"}
CALC_SPAN_RE = re.compile(r"<calc>([^<]*)</calc>")
CALC_OPEN_ID = 6

EXISTING_CALC_ALLOWED_TOKENS = (
    7, 13, 15, 18, 25, 29, 37, 45, 47, 51, 53, 95, 117, 125, 202, 250, 327,
    909, 929, 931, 935, 937, 938, 939, 940, 942, 945, 946, 947, 948, 949, 953, 962,
    981, 982, 983, 984, 985, 986, 988, 989, 990, 992, 995, 996, 997, 998, 1000, 1001,
    1003, 1004, 1006, 1011, 1012, 1017,
)


def read_nonempty_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required dataset file: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def merge_and_shuffle_datasets() -> tuple[int, int, int]:
    v1_lines = read_nonempty_lines(TRAIN_V1_PATH)
    calc2_lines = read_nonempty_lines(CALC2_EXT_PATH)
    kept_v1: list[str] = []
    for line in v1_lines:
        cat = json.loads(line).get("category", "")
        if cat in DROP_CATEGORIES:
            continue
        mult = WORD_OVERSAMPLE.get(cat, 1)
        kept_v1.extend([line] * mult)
    merged = kept_v1 + calc2_lines * CALC2_OVERSAMPLE
    rng = random.Random(SEED)
    rng.shuffle(merged)
    MERGED_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MERGED_OUT_PATH.write_text("\n".join(merged) + "\n", encoding="utf-8")
    return len(kept_v1), len(calc2_lines), len(merged)


def compute_calc_allowed_tokens(calc2_lines: list[str]) -> list[int]:
    if not TOKENIZER_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing tokenizer model: {TOKENIZER_MODEL_PATH}")
    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER_MODEL_PATH))
    allowed: set[int] = set(EXISTING_CALC_ALLOWED_TOKENS)
    for line in calc2_lines:
        for match in CALC_SPAN_RE.finditer(line):
            expr = match.group(1)
            for tid in sp.encode(f"<calc>{expr}</calc>", out_type=int):
                if tid != CALC_OPEN_ID:
                    allowed.add(int(tid))
            for tid in sp.encode(expr, out_type=int):
                allowed.add(int(tid))
    return sorted(allowed)


def format_c_array(tokens: list[int], per_line: int = 16) -> str:
    lines = ["static const uint16_t calc_allowed_tokens[] = {"]
    for i in range(0, len(tokens), per_line):
        chunk = ", ".join(str(t) for t in tokens[i : i + per_line])
        suffix = "," if i + per_line < len(tokens) else ""
        lines.append(f"    {chunk}{suffix}")
    lines.append("};")
    return "\n".join(lines)


def main() -> None:
    v1_count, calc2_count, total_count = merge_and_shuffle_datasets()
    calc2_lines = read_nonempty_lines(CALC2_EXT_PATH)
    allowed_tokens = compute_calc_allowed_tokens(calc2_lines)

    print(
        f"Merged {v1_count} train_v1 + {CALC2_OVERSAMPLE}x{calc2_count} train_calc2_ext "
        f"= {total_count} rows -> {MERGED_OUT_PATH}"
    )
    print(f"calc_allowed_tokens count: {len(allowed_tokens)}")
    print(format_c_array(allowed_tokens))
    print("\nStart training command:")
    print(
        "DATA=datasets/stage3_tool_train/train_v2_merged.jsonl "
        "OUT=build/S3-T24 EXP=experiments/S3_tool_finetune_v2 ITERS=4000 "
        "train/run_s3_tool_finetune.sh"
    )


if __name__ == "__main__":
    main()

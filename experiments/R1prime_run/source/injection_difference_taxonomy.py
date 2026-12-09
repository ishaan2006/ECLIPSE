"""R1' analysis: classify every training/runtime injection difference reported by F96. [host-int]

Read-only. Reuses the F96 comparison (tools/f96_injection_parity.compare_row) and adds a taxonomy:
  - where each difference sits relative to its `<calc>` result span (placement),
  - which token ID it is (929 = standalone leading-space piece),
  - whether the runtime-injected result is identical to the training result after the 929 strip,
  - whether the same training row would match if the training encoder used R1's strip.
Usage: python experiments/R1prime_run/source/injection_difference_taxonomy.py <train.jsonl> [--output <md>]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sentencepiece as spm

from tools.f96_injection_parity import compare_row
from train.stage3_dataset import (
    CALC_SPAN_RE,
    DEFAULT_TOKENIZER_PATH,
    LEADING_SPACE_TOKEN_ID,
    encode_calc_result_tokens,
)


def result_spans(conversation: dict) -> list[tuple[str, str]]:
    """(result_text, calc_expression) for every injected result in bot turns."""
    spans = []
    for turn in conversation["turns"]:
        if turn["role"] != "bot":
            continue
        for match in CALC_SPAN_RE.finditer(turn["text"]):
            spans.append((match.group(3), match.group(2)))
    return spans


def classify(rows: list[dict], processor) -> dict:
    counts: Counter[str] = Counter()
    by_result_shape: Counter[str] = Counter()
    by_prefix_piece: Counter[str] = Counter()
    rows_fully_explained = 0
    for row in rows:
        report = compare_row(row, processor, 0)
        spans = result_spans(row)
        counts["spans"] += len(spans)
        counts["rows"] += 1
        diffs = report["differences"]
        counts["difference_records"] += len(diffs)
        for diff in diffs:
            counts[f"status:{diff['status']}"] += 1
            counts[f"training_token_is_929:{diff['training_token_id'] == LEADING_SPACE_TOKEN_ID}"] += 1
        # Shape of each result: does its standalone encoding start with 929, and is it all digits / ERR?
        for result_text, _expr in spans:
            standalone = processor.encode(result_text, out_type=int)
            stripped = encode_calc_result_tokens(result_text, processor)
            shape = ("ERR" if result_text == "ERR" else "negative" if result_text.startswith("-") else "nonnegative")
            by_result_shape[f"{shape}:standalone_starts_929={bool(standalone and standalone[0] == LEADING_SPACE_TOKEN_ID)}"] += 1
            by_prefix_piece[f"standalone_len={len(standalone)} stripped_len={len(stripped)}"] += 1
        # Corrected comparison: remove the 929 that the training encoder placed before each result span.
        training_after_r1 = [t for i, t in enumerate(report["training_tokens"])
                             if not any(d["status"] == "only_training" and d["training_index"] == i for d in diffs)]
        if training_after_r1 == report["runtime_tokens"]:
            rows_fully_explained += 1
        counts["rows_match_after_removing_only_training_929"] += int(training_after_r1 == report["runtime_tokens"])
        counts["rows_all_spans_ERR"] += int(bool(spans) and all(text == "ERR" for text, _ in spans))
        counts["rows_with_difference_and_multi_span"] += int(bool(diffs) and len(spans) > 1)
        counts["training_token_929_total"] += report["training_tokens"].count(LEADING_SPACE_TOKEN_ID)
        counts["runtime_token_929_total"] += report["runtime_tokens"].count(LEADING_SPACE_TOKEN_ID)
        counts["rows_with_diff"] += int(bool(diffs))
    counts["rows_fully_explained_by_929_placement"] = rows_fully_explained
    return {"counts": dict(counts), "result_shape": dict(by_result_shape), "standalone_lengths": dict(by_prefix_piece)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    processor = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    rows = [json.loads(line) for line in args.jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = classify(rows, processor)
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

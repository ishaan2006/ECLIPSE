"""Build a tokenized JSONL input from Stage 3 chat conversations (explicit preparation, not part of collection).

Encodes each conversation with the project's own encoder (train/stage3_dataset.py) and the frozen tok_v1
tokenizer, then feeds the model the same way training does: inputs = token_ids[:-1]. Rows whose input is longer
than the model's max_seq_len are never truncated silently: they are either skipped or cut to the training window,
and the counts are written to a summary file next to the output.

Usage:
    PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.prepare_stage3_chat_input \
        --conversations datasets/stage3_chat/train/chat_train.jsonl \
        --tokenizer datasets/stage3_tok_v1/tok_v1.model --max-seq-len 128 \
        --overlong skip --output build/ffn_observatory/inputs/chat_train_tok.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import sentencepiece as spm

from train.stage3_dataset import encode_conversation_with_bot_and_calc_mask


def prepare(conversations: Path, tokenizer: Path, output: Path, max_seq_len: int, overlong: str) -> dict:
    if overlong not in ("skip", "cut-to-training-window"):
        raise ValueError(f"overlong must be 'skip' or 'cut-to-training-window', got {overlong!r}")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer))
    counts = {"conversations": 0, "written": 0, "skipped_overlong": 0, "cut_to_window": 0, "skipped_no_bot_tokens": 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    with conversations.open("r", encoding="utf-8") as source, output.open("w", encoding="utf-8") as sink:
        for index, line in enumerate(source):
            if not line.strip():
                continue
            counts["conversations"] += 1
            encoded = encode_conversation_with_bot_and_calc_mask(json.loads(line), processor)
            if sum(encoded.loss_mask[1:]) == 0:
                counts["skipped_no_bot_tokens"] += 1
                continue
            model_input = list(encoded.token_ids[:-1])
            if len(model_input) > max_seq_len:
                if overlong == "skip":
                    counts["skipped_overlong"] += 1
                    continue
                model_input = model_input[:max_seq_len]
                counts["cut_to_window"] += 1
            sink.write(json.dumps({"sample_id": f"chat_train_{index:05d}", "token_ids": model_input,
                                   "group": encoded.style}) + "\n")
            counts["written"] += 1
    summary = {
        "conversations_path": str(conversations),
        "conversations_sha256": hashlib.sha256(conversations.read_bytes()).hexdigest(),
        "tokenizer_path": str(tokenizer),
        "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        "vocabulary_size": processor.get_piece_size(),
        "max_seq_len": max_seq_len,
        "overlong_policy": overlong,
        "input_convention": "token_ids[:-1] as in train/stage3_dataset.py:sample_chat_batch",
        "content_note": "training-corpus rows; not the protected or development evaluation splits",
        "counts": counts,
    }
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--conversations", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--overlong", default="skip", choices=["skip", "cut-to-training-window"])
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args(argv)
    summary = prepare(arguments.conversations, arguments.tokenizer, arguments.output, arguments.max_seq_len,
                      arguments.overlong)
    print(json.dumps(summary["counts"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

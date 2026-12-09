"""Build the F51 probe candidate: excludes training prompts and the 133 selection prompts (no eval read).

    PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.research.build_probe_candidate \
        --out experiments/F51_probe_split/candidate_v1 --seed 20261113 --count 200

The eval overlap is NOT checked here. The owner runs tools/probe_eval_overlap_check.py on the output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sentencepiece as spm

from tools.ffn_observatory.research.probe_split import build_candidate
from train.stage3_dataset import DEFAULT_TOKENIZER_PATH, load_encoded_chat_jsonl, split_selection_rows_out_of_training

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
TRAINING_PATHS = (
    REPOSITORY_ROOT / "datasets/stage3_chat/train/chat_train_45tok.jsonl",
    REPOSITORY_ROOT / "datasets/stage3_chat/arithmetic/arith_unit_train.jsonl",
)
CHAT_TRAIN_PATH = REPOSITORY_ROOT / "datasets/stage3_chat/train/chat_train_45tok.jsonl"


def selection_user_texts() -> tuple[list[str], int]:
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    chat = load_encoded_chat_jsonl(CHAT_TRAIN_PATH, processor)
    _, selection = split_selection_rows_out_of_training(chat)
    if len(selection) != 133:
        raise AssertionError(f"expected 133 selection rows, got {len(selection)}")
    texts = []
    for example in selection:
        texts.extend(turn["text"] for turn in example.raw_conversation["turns"] if turn["role"] == "user")
    return texts, len(selection)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=200)
    arguments = parser.parse_args(argv)
    texts, selection_rows = selection_user_texts()
    manifest = build_candidate(out_directory=arguments.out, seed=arguments.seed, count=arguments.count,
                               training_paths=list(TRAINING_PATHS), selection_prompts=texts,
                               selection_rows=selection_rows)
    print(json.dumps({key: manifest[key] for key in ("probe_count", "digit_length_counts",
                                                      "overlap_with_training_or_selection", "frozen")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

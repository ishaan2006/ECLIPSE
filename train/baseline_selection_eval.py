"""Accuracy on the 133 held-out selection rows only, shipped decode mode. [host]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import sentencepiece as spm
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from train.stage3_dataset import (
    DEFAULT_TOKENIZER_PATH,
    evaluate_arithmetic_eval_metrics,
    load_encoded_chat_jsonl,
    split_selection_rows_out_of_training,
)
from train.stage3_model import Stage3Config, Stage3LanguageModel
from train.train_stage3_teacher import choose_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or choose_device()
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))

    chat_dir = REPOSITORY_ROOT / "datasets/stage3_chat"
    chat_train = load_encoded_chat_jsonl(chat_dir / "train/chat_train_45tok.jsonl", processor, max_seq_len=128)
    _, selection = split_selection_rows_out_of_training(chat_train)
    if len(selection) != 133:
        raise AssertionError(f"expected 133 selection rows, got {len(selection)}")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config_dict = dict(checkpoint["config"])
    config_dict["layer_types"] = tuple(config_dict["layer_types"])
    model = Stage3LanguageModel(Stage3Config(**config_dict)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    metrics = evaluate_arithmetic_eval_metrics(model, selection, processor, device=device)
    print(json.dumps({
        "measurement_label": "[host]",
        "checkpoint": str(args.checkpoint),
        "device": device,
        "selection_rows": len(selection),
        "metrics": metrics,
    }, indent=2, default=str))


if __name__ == "__main__":
    main()

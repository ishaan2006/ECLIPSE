"""Repeat only the injected-mode loop census after the R1 tokenizer fix [host]."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.run_e038_localization import load_models
from train.stage3_dataset import (
    DEFAULT_TOKENIZER_PATH,
    build_prompt_before_last_bot_turn,
    generate_bot_reply_with_calc_runtime,
    load_encoded_chat_jsonl,
    split_selection_rows_out_of_training,
)
from train.train_stage3_teacher import choose_device


def main() -> None:
    device = choose_device()
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    student, _ = load_models(device)
    examples = load_encoded_chat_jsonl(ROOT / "datasets/stage3_chat/train/chat_train_45tok.jsonl", processor)
    _, selection = split_selection_rows_out_of_training(examples)
    if len(selection) != 133:
        raise AssertionError(f"expected fixed 133-row selection split, got {len(selection)}")
    repeat_rows = 0
    total_closes = 0
    for example in selection:
        prompt, _ = build_prompt_before_last_bot_turn(example.raw_conversation, processor)
        reply_text, _, _ = generate_bot_reply_with_calc_runtime(
            student, prompt, processor, max_new_tokens=45, max_seq_len=128, device=device
        )
        closes = reply_text.count("</calc>")
        repeat_rows += int(closes >= 2)
        total_closes += closes
    output = ROOT / "experiments/R1_runtime_injection"
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["mode", "metric", "value", "n", "label"])
        writer.writeheader()
        writer.writerow({"mode": "student_injected_after_R1", "metric": "repeat_rows", "value": repeat_rows,
                         "n": len(selection), "label": "[host]"})
        writer.writerow({"mode": "student_injected_after_R1", "metric": "repeat_rate",
                         "value": repeat_rows / len(selection), "n": len(selection), "label": "[host]"})
        writer.writerow({"mode": "student_injected_after_R1", "metric": "total_closing_tokens",
                         "value": total_closes, "n": len(selection), "label": "[host]"})
    print(f"[host] injected_mode_repeat_rows={repeat_rows}/{len(selection)} rate={repeat_rows/len(selection):.6f}")


if __name__ == "__main__":
    main()

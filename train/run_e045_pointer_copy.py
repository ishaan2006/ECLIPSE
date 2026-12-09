"""E045 pointer-style digit copy: train on TRAINING rows, evaluate on the 133-row selection split only [host]."""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.run_e038_localization import load_models, token_classes
from train.stage3_dataset import (
    DEFAULT_TOKENIZER_PATH,
    evaluate_arithmetic_eval_metrics,
    evaluate_bot_token_loss,
    load_encoded_chat_jsonl,
    sample_chat_batch,
    split_selection_rows_out_of_training,
)
from train.stage3_pointer_copy import DigitPointerHead, PointerStudent, compute_inside_calc_mask_and_open_index
from train.train_stage3_teacher import choose_device

EPOCHS = 20
LEARNING_RATE = 3e-3
BATCH_ROWS = 32
SEED = 0
OUT = ROOT / "experiments/E045_pointer_copy"


def one_sided_sign_p(b: int, c: int) -> float:
    if b <= c:
        return 1.0
    return sum(math.comb(b + c, i) for i in range(b, b + c + 1)) / (2 ** (b + c))


def build_digit_token_mask(processor) -> torch.Tensor:
    return torch.tensor([any(ch.isdigit() for ch in processor.decode([v])) for v in range(processor.get_piece_size())],
                        dtype=torch.bool)


def train_head(student, head, training_rows, device):
    optimizer = torch.optim.Adam(head.parameters(), lr=LEARNING_RATE)
    rng = np.random.default_rng(SEED)
    steps = EPOCHS * math.ceil(len(training_rows) / BATCH_ROWS)
    wrapper = PointerStudent(student, head)
    losses = []
    for _ in range(steps):
        inputs, targets, mask = sample_chat_batch(training_rows, BATCH_ROWS, 128, rng, device)
        inside, _ = compute_inside_calc_mask_and_open_index(inputs)
        weight = mask * inside.to(mask.dtype)
        if float(weight.sum()) == 0:
            continue
        logits = wrapper(inputs)
        per_token = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
        loss = (per_token * weight.reshape(-1)).sum() / weight.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


@torch.no_grad()
def count_wrong_expression_digit_positions(model, rows, processor, device):
    wrong = total = 0
    for ex in rows:
        ids = torch.tensor([list(ex.token_ids[:-1])], dtype=torch.long, device=device)
        pred = model(ids)[0].argmax(-1).cpu().tolist()
        for pos, label in enumerate(token_classes(list(ex.token_ids[1:]), processor)):
            if label == "expr_digit":
                total += 1
                wrong += int(pred[pos] != ex.token_ids[pos + 1])
    return wrong, total


def evaluate_arm(name, model, rows, processor, device):
    diag = evaluate_arithmetic_eval_metrics(model, rows, processor, device=device, keep_records=True)
    correct = [bool(r["answer_correct"]) for r in diag["records"]]
    syntax = sum(bool(r["syntax_valid"]) for r in diag["records"])
    wrong, total = count_wrong_expression_digit_positions(model, rows, processor, device)
    return {"name": name, "correct": correct, "syntax_valid_rows": syntax,
            "bot_loss": evaluate_bot_token_loss(model, rows, seq_len=128, device=device),
            "wrong_digit_positions": wrong, "digit_positions": total}


def main():
    device = choose_device()
    torch.manual_seed(SEED)
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    student, _ = load_models(device)
    for parameter in student.parameters():
        parameter.requires_grad_(False)
    chat = load_encoded_chat_jsonl(ROOT / "datasets/stage3_chat/train/chat_train_45tok.jsonl", processor)
    training_rows, selection_rows = split_selection_rows_out_of_training(chat)
    if len(selection_rows) != 133:
        raise AssertionError(f"expected the fixed 133-row selection split, got {len(selection_rows)}")
    digit_mask = build_digit_token_mask(processor).to(device)
    arms = {"baseline": evaluate_arm("baseline", student, selection_rows, processor, device)}
    print("baseline", {k: v for k, v in arms["baseline"].items() if k != "correct"}, flush=True)
    arm_info = {}
    for name, uniform in (("control_uniform", True), ("pointer", False)):
        torch.manual_seed(SEED)
        head = DigitPointerHead(student.config.width, digit_mask, uniform_scores=uniform).to(device)
        start = time.time()
        losses = train_head(student, head, training_rows, device)
        head.eval()
        arm_info[name] = {"train_seconds": time.time() - start, "steps": len(losses),
                          "first_20_step_loss": float(np.mean(losses[:20])),
                          "last_20_step_loss": float(np.mean(losses[-20:])),
                          "boost_scale": float(torch.exp(head.log_boost_scale).item())}
        arms[name] = evaluate_arm(name, PointerStudent(student, head), selection_rows, processor, device)
        print(name, arm_info[name], flush=True)
    base = arms["baseline"]["correct"]
    rows = []
    for name, arm in arms.items():
        b = sum((not x) and y for x, y in zip(base, arm["correct"], strict=True))
        c = sum(x and (not y) for x, y in zip(base, arm["correct"], strict=True))
        rows.append({"arm": name, "selection_correct_rows": sum(arm["correct"]), "paired_b": b, "paired_c": c,
                     "sign_test_p": one_sided_sign_p(b, c), "syntax_valid_rows": arm["syntax_valid_rows"],
                     "selection_bot_loss": arm["bot_loss"], "wrong_digit_positions": arm["wrong_digit_positions"],
                     "digit_positions": arm["digit_positions"], "n": len(selection_rows), "label": "[host]"})
    with (OUT / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "raw_summary.json").write_text(json.dumps({"arms": arm_info, "rows": rows}, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

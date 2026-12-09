"""E045 control and treatment fine-tunes of the frozen student; selection split (133 rows) only [host].

Control: existing active training rows (selection split removed). Treatment: same plus synthetic varied-digit rows.
Both arms: identical seed, steps, batch size, lr schedule, chat-only cross entropy. Nothing reads the 150-row eval
or the old 45-token eval.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.distill_stage3_student import load_stage3_final_config
from train.stage3_dataset import (
    DEFAULT_TOKENIZER_PATH,
    evaluate_arithmetic_eval_metrics,
    load_encoded_chat_jsonl,
    masked_cross_entropy_loss,
    sample_chat_batch,
    split_selection_rows_out_of_training,
)
from train.stage3_model import Stage3LanguageModel

EXPERIMENT_DIR = ROOT / "experiments/E045_digit_length_variety"
DATA_DIR = ROOT / "datasets/stage3_chat/digit_length"
ACTIVE_PATH = ROOT / "datasets/stage3_chat/train/chat_train_45tok.jsonl"
START_CHECKPOINT = ROOT / "build/S3-T19b/student_best.pt"


@torch.no_grad()
def evaluate_selection(model, rows, processor, device, keep_records=False):
    return evaluate_arithmetic_eval_metrics(model, rows, processor, device=device, keep_records=keep_records)


def sha256_of_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def learning_rate_at_step(step: int, total_steps: int, peak_lr: float, min_lr: float) -> float:
    warmup = max(1, total_steps // 10)
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def load_student(device: str):
    saved = torch.load(START_CHECKPOINT, map_location=device, weights_only=False)
    config = load_stage3_final_config(ROOT / "train/configs/stage3_final.json")
    student = Stage3LanguageModel(config).to(device)
    student.load_state_dict(saved["model_state_dict"], strict=True)
    student.freeze_all_power_of_two_shifts()
    return student, config


def run_arm(arm_name, training_rows, selection_rows, processor, device, args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    student, config = load_student(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.peak_lr, weight_decay=0.04)
    history = []
    started = time.time()
    student.train()
    for step in range(args.iterations):
        lr = learning_rate_at_step(step, args.iterations, args.peak_lr, args.peak_lr / 10)
        for group in optimizer.param_groups:
            group["lr"] = lr
        inputs, targets, masks = sample_chat_batch(training_rows, args.batch_size, config.max_seq_len, rng, device)
        loss = masked_cross_entropy_loss(student(inputs), targets, masks)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.iterations:
            metrics = evaluate_selection(student, selection_rows, processor, device=device)["overall"]
            history.append({"arm": arm_name, "iteration": step + 1, "train_ce_loss": round(float(loss.item()), 4),
                            "selection_answer_correct_rows": round(metrics["calc_answer_accuracy"] * len(selection_rows)),
                            "selection_bot_loss": round(metrics["bot_token_loss"], 4),
                            "elapsed_sec": round(time.time() - started, 1)})
            print(history[-1], flush=True)
            student.train()
    # Final checkpoint (not best-of) is scored, so both arms are compared at the same step.
    selection = evaluate_selection(student, selection_rows, processor, device=device, keep_records=True)
    checkpoint_path = ROOT / "build/E045_digit_length_variety" / f"{arm_name}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": student.state_dict(), "iterations": args.iterations}, checkpoint_path)
    return selection, history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--peak-lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=20261112)
    args = parser.parse_args()
    if min(args.iterations, args.batch_size, args.eval_every) <= 0 or args.peak_lr <= 0:
        raise ValueError("iterations, batch size, evaluation interval and learning rate must be positive")
    def expire_time_box(signum, frame):
        raise TimeoutError("E045 reached its 7200-second total wall-clock limit")
    signal.signal(signal.SIGALRM, expire_time_box)
    signal.alarm(7200)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; this experiment requires MPS and does not fall back to CPU")
    device = "mps"
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))

    active = load_encoded_chat_jsonl(ACTIVE_PATH, processor, max_seq_len=128)
    control_rows, selection_rows = split_selection_rows_out_of_training(active)
    if len(selection_rows) != 133:
        raise AssertionError(f"expected the fixed 133-row selection split, got {len(selection_rows)}")
    synthetic_path = DATA_DIR / "E045_varied_digit_length_train.jsonl"
    synthetic_rows = load_encoded_chat_jsonl(synthetic_path, processor, max_seq_len=128)
    treatment_rows = control_rows + synthetic_rows
    # Actual treatment rows only: never include the selection split in this file.
    mixed_path = DATA_DIR / "E045_mixed_active_plus_synthetic_train.jsonl"
    mixed_path.write_text("".join(json.dumps(row.raw_conversation) + "\n" for row in treatment_rows))

    # Baseline: the frozen starting checkpoint with no further training.
    base, _ = load_student(device)
    baseline_selection = evaluate_selection(base, selection_rows, processor, device=device, keep_records=True)
    del base

    outputs = {"baseline_frozen_start": (baseline_selection, [])}
    for arm_name, rows in (("control_existing_data", control_rows), ("treatment_varied_digit_length", treatment_rows)):
        outputs[arm_name] = run_arm(arm_name, rows, selection_rows, processor, device, args)

    flags = {arm: [r["answer_correct"] for r in out[0]["records"]] for arm, out in outputs.items()}
    t, c = flags["treatment_varied_digit_length"], flags["control_existing_data"]
    b = sum(1 for x, y in zip(t, c) if x and not y)
    c_only = sum(1 for x, y in zip(t, c) if y and not x)
    n = b + c_only
    p_value = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(min(b, c_only) + 1)) / 2 ** n) if n else 1.0
    summary = {"label": "[host]", "args": vars(args), "paired_treatment_vs_control": {
        "b_treatment_right_control_wrong": b, "c_control_right_treatment_wrong": c_only, "sign_test_two_sided_p": p_value}}
    rows_out = []
    for arm, (selection, history) in outputs.items():
        correct = sum(r["answer_correct"] for r in selection["records"])
        summary[arm] = {"selection_answer_correct_rows": correct, "selection_overall": selection["overall"],
                        "selection_per_category": selection["per_category"], "history": history}
        rows_out.append({"arm": arm, "metric": "selection_answer_correct_rows_of_133", "value": correct})
        rows_out.append({"arm": arm, "metric": "selection_calc_syntax_valid_rate", "value": round(selection["overall"]["calc_syntax_valid_rate"], 4)})
        rows_out.append({"arm": arm, "metric": "selection_bot_token_loss", "value": round(selection["overall"]["bot_token_loss"], 4)})
    rows_out += [{"arm": "paired_treatment_vs_control", "metric": "b", "value": b},
                 {"arm": "paired_treatment_vs_control", "metric": "c", "value": c_only},
                 {"arm": "paired_treatment_vs_control", "metric": "sign_test_two_sided_p", "value": round(p_value, 4)}]
    with (EXPERIMENT_DIR / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["arm", "metric", "value", "measurement_source"])
        writer.writeheader()
        for row in rows_out:
            writer.writerow({**row, "measurement_source": "host"})
    summary["hashes"] = {"start_checkpoint_sha256": sha256_of_file(START_CHECKPOINT),
                         "synthetic_train_sha256": sha256_of_file(synthetic_path),
                         "mixed_train_sha256": sha256_of_file(mixed_path),
                         "active_train_sha256": sha256_of_file(ACTIVE_PATH)}
    (EXPERIMENT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    treatment = summary["treatment_varied_digit_length"]
    control = summary["control_existing_data"]
    gain = treatment["selection_answer_correct_rows"] - control["selection_answer_correct_rows"]
    loss_ratio = treatment["selection_overall"]["bot_token_loss"] / control["selection_overall"]["bot_token_loss"]
    keep = gain >= 6 and p_value < 0.10 and loss_ratio <= 1.10
    (EXPERIMENT_DIR / "conclusions.md").write_text(
        f"# E045 conclusions [host]\n\nDecision: {'keep' if keep else 'reject'}. "
        f"Treatment minus control: {gain} of 133 rows (required >=6). "
        f"Paired sign test: b={b}, c={c_only}, p={p_value:.6g} (required <0.10). "
        f"Bot loss ratio: {loss_ratio:.6g} (required <=1.10).\n\n"
        "Only the fixed 133-row selection split was evaluated. No device result.\n")
    (EXPERIMENT_DIR / "DONE").write_text("Completed both arms; see summary.json [host]\n")
    print(json.dumps({k: v for k, v in summary.items() if k in ("paired_treatment_vs_control", "hashes")}, indent=2))



if __name__ == "__main__":
    main()

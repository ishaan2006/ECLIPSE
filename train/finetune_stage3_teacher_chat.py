"""S3-T18 (E030): Fine-tune the pretrained Stage 3 23.1M Llama teacher on the frozen Stage 3 chat corpus.

Loss is computed strictly on bot turns and zeroed on injected `<calc>` result digits (`train/stage3_dataset.py`).
Evaluates held-out bot-token cross-entropy loss and free-running metrics before and after fine-tuning (`[host]`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from torch import nn

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SYS_PATH_BEFORE = list(sys.path)
sys.path.insert(0, str(REPOSITORY_ROOT / "third_party/llama2.c"))
from model import ModelArgs, Transformer

sys.path[:] = _SYS_PATH_BEFORE

from train.stage3_dataset import (
    DEFAULT_TOKENIZER_PATH,
    evaluate_arithmetic_eval_metrics,
    evaluate_bot_token_loss,
    evaluate_free_running_chat_metrics,
    load_encoded_chat_jsonl,
    masked_cross_entropy_loss,
    sample_chat_batch,
    split_selection_rows_out_of_training,
)
from train.train_stage3_teacher import MODEL_ARGUMENTS, choose_device


class TeacherSequenceWrapper(nn.Module):
    """Wraps llama2.c `Transformer` so `forward(tokens)` returns full-sequence logits `[B, T, V]`."""

    def __init__(self, transformer: Transformer) -> None:
        super().__init__()
        self.transformer = transformer

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens.contiguous()
        return self.transformer(tokens, targets=tokens)


def learning_rate_at_step(step: int, total_steps: int, peak_lr: float = 3e-4, min_lr: float = 3e-5) -> float:
    warmup = max(1, total_steps // 10)
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pretrained-checkpoint",
        type=Path,
        default=REPOSITORY_ROOT / "build/S3-T08/teacher_pretrained.pt",
    )
    parser.add_argument(
        "--output-checkpoint",
        type=Path,
        default=REPOSITORY_ROOT / "build/S3-T18/teacher_chat.pt",
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=REPOSITORY_ROOT / "experiments/E030_teacher_chat_finetune",
    )
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--train-data", type=Path, default=None, help="chat jsonl to train on (default: the arithmetic pivot file); the tool-use data is datasets/stage3_tool_train/train_v1.jsonl")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = choose_device()
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))

    chat_dir = REPOSITORY_ROOT / "datasets/stage3_chat"
    train_examples = load_encoded_chat_jsonl(args.train_data or chat_dir / "train/chat_train_45tok.jsonl", processor, max_seq_len=128)
    train_examples, selection_examples = split_selection_rows_out_of_training(train_examples)
    eval_general = load_encoded_chat_jsonl(chat_dir / "eval/general_45tok.jsonl", processor, max_seq_len=128)
    eval_recall = load_encoded_chat_jsonl(chat_dir / "eval/name_recall_45tok.jsonl", processor, max_seq_len=128)
    eval_calc = load_encoded_chat_jsonl(chat_dir / "eval/calc_45tok.jsonl", processor, max_seq_len=128)
    eval_all = eval_general + eval_recall + eval_calc
    arithmetic_eval = load_encoded_chat_jsonl(chat_dir / "arithmetic/arith_unit_eval.jsonl", processor, max_seq_len=128)

    saved = torch.load(args.pretrained_checkpoint, map_location=device, weights_only=False)
    model_args = saved.get("model_arguments", MODEL_ARGUMENTS)
    base_teacher = Transformer(ModelArgs(**model_args)).to(device)
    base_teacher.load_state_dict(saved["model_state_dict"])
    teacher = TeacherSequenceWrapper(base_teacher).to(device)
    parameter_count = sum(p.numel() for p in set(base_teacher.parameters()))

    started_at = time.time()
    bot_loss_before = evaluate_bot_token_loss(teacher, eval_all, seq_len=128, device=device)
    arithmetic_before = evaluate_arithmetic_eval_metrics(teacher, arithmetic_eval, processor, device=device)
    metrics_before = evaluate_free_running_chat_metrics(
        teacher, eval_general, eval_recall, eval_calc, processor, device=device
    )

    optimizer = base_teacher.configure_optimizers(0.05, 3e-4, (0.9, 0.95), device)
    rng = np.random.default_rng(args.seed)

    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.experiment_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, float | int]] = [
        {
            "iteration": 0,
            "train_bot_loss": round(bot_loss_before, 4),
            "eval_bot_loss": round(bot_loss_before, 4),
            "arith_eval_bot_loss": round(arithmetic_before["overall"]["bot_token_loss"], 4),
            "learning_rate": round(learning_rate_at_step(0, args.iterations), 6),
            "elapsed_sec": round(time.time() - started_at, 2),
        }
    ]
    best_selection_key = (-1.0, -float("inf"))  # (expression accuracy, -loss) on held-out TRAINING rows

    for step in range(args.iterations):
        lr = learning_rate_at_step(step, args.iterations)
        for group in optimizer.param_groups:
            group["lr"] = lr
        inp, tgt, msk = sample_chat_batch(train_examples, args.batch_size, 128, rng, device)
        logits = teacher(inp)
        loss = masked_cross_entropy_loss(logits, tgt, msk)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_teacher.parameters(), 1.0)
        optimizer.step()

        step_num = step + 1
        if step_num % args.eval_every == 0 or step_num == args.iterations:
            eval_loss = evaluate_bot_token_loss(teacher, eval_all, seq_len=128, device=device)
            arith_loss = evaluate_bot_token_loss(teacher, arithmetic_eval, seq_len=128, device=device)
            if args.train_data is not None:
                sel_loss = evaluate_bot_token_loss(teacher, selection_examples, seq_len=128, device=device)
                selection_key = (0.0, -sel_loss)
            else:
                selection = evaluate_arithmetic_eval_metrics(teacher, selection_examples, processor, device=device)
                selection_key = (selection["overall"]["calc_answer_accuracy"], -selection["overall"]["bot_token_loss"])
            rec = {
                "iteration": step_num,
                "train_bot_loss": round(float(loss.detach().cpu().item()), 4),
                "eval_bot_loss": round(eval_loss, 4),
                "arith_eval_bot_loss": round(arith_loss, 4),
                "selection_expression_accuracy": round(selection_key[0], 4),
                "selection_bot_loss": round(-selection_key[1], 4),
                "learning_rate": round(lr, 6),
                "elapsed_sec": round(time.time() - started_at, 2),
            }
            history.append(rec)
            if selection_key > best_selection_key:
                best_selection_key = selection_key
                torch.save(
                    {
                        "model_state_dict": base_teacher.state_dict(),
                        "model_arguments": model_args,
                        "iteration": step_num,
                        "eval_bot_loss": eval_loss,
                        "selection_expression_accuracy": selection_key[0],
                        "selection_bot_loss": -selection_key[1],
                        "bot_loss_before": bot_loss_before,
                        "parameter_count": parameter_count,
                    },
                    args.output_checkpoint,
                )

    best_saved = torch.load(args.output_checkpoint, map_location=device, weights_only=False)
    base_teacher.load_state_dict(best_saved["model_state_dict"])
    bot_loss_after = evaluate_bot_token_loss(teacher, eval_all, seq_len=128, device=device)
    arithmetic_after = evaluate_arithmetic_eval_metrics(
        teacher, arithmetic_eval, processor, device=device, keep_records=True
    )
    metrics_after = evaluate_free_running_chat_metrics(
        teacher, eval_general, eval_recall, eval_calc, processor, device=device
    )
    elapsed_sec = round(time.time() - started_at, 2)

    summary = {
        "status": "done",
        "device": device,
        "parameter_count": parameter_count,
        "iterations": args.iterations,
        "batch_size": args.batch_size,
        "bot_loss_before": round(bot_loss_before, 4),
        "bot_loss_after": round(bot_loss_after, 4),
        "bot_loss_reduction": round(bot_loss_before - bot_loss_after, 4),
        "metrics_before": {k: round(float(v), 4) for k, v in metrics_before.items()},
        "metrics_after": {k: round(float(v), 4) for k, v in metrics_after.items()},
        "arithmetic_before": arithmetic_before["overall"],
        "arithmetic_after": arithmetic_after["overall"],
        "arithmetic_after_per_category": arithmetic_after["per_category"],
        "elapsed_sec": elapsed_sec,
        "checkpoint": str(args.output_checkpoint),
    }
    (args.output_checkpoint.parent / "DONE").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    args.experiment_dir.mkdir(parents=True, exist_ok=True)
    with (args.experiment_dir / "arithmetic_eval_records.jsonl").open("w", encoding="utf-8") as handle:
        for record in arithmetic_after["records"]:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    with (args.experiment_dir / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["iteration", "train_bot_loss", "eval_bot_loss", "arith_eval_bot_loss", "selection_expression_accuracy", "selection_bot_loss", "learning_rate", "elapsed_sec"],
        )
        writer.writeheader()
        writer.writerows(history)

    (args.experiment_dir / "configuration.json").write_text(
        json.dumps(
            {
                "experiment_id": "E030_teacher_chat_finetune",
                "label": "[host]",
                "seed": args.seed,
                "device": device,
                "pretrained_checkpoint": str(args.pretrained_checkpoint),
                "output_checkpoint": str(args.output_checkpoint),
                "model_arguments": model_args,
                "parameter_count": parameter_count,
                "iterations": args.iterations,
                "batch_size": args.batch_size,
                "history": history,
                "summary": summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

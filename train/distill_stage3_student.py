"""S3-T19 (E033): Stage 3 student distillation plus QAT from the chat-fine-tuned Llama teacher.

Loads the architecture config from `train/configs/stage3_final.json` (warm-started from
`build/S3-T17/winner_checkpoint.pt` if present) and distills from `build/S3-T18/teacher_chat.pt`
using `0.5 * KL(teacher || student) + 0.5 * CE` on mixed SimpleStories + chat batches with:
- QAT active on every forward pass
- Power-of-two shift scales frozen halfway through training
- Hard top-32 ReLU-squared mask
- Bot-turn loss mask with zero loss on injected `<calc>` result digits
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
import torch.nn.functional as F

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SYS_PATH_BEFORE = list(sys.path)
sys.path.insert(0, str(REPOSITORY_ROOT / "third_party/llama2.c"))
from model import ModelArgs, Transformer

sys.path[:] = _SYS_PATH_BEFORE

from train.finetune_stage3_teacher_chat import TeacherSequenceWrapper
from train.stage3_dataset import (
    DEFAULT_TOKENIZER_PATH,
    evaluate_arithmetic_eval_metrics,
    evaluate_bot_token_loss,
    evaluate_free_running_chat_metrics,
    evaluate_story_validation_loss,
    load_encoded_chat_jsonl,
    sample_chat_batch,
    sample_story_batch,
    split_selection_rows_out_of_training,
)
from train.stage3_model import Stage3Config, Stage3LanguageModel
from train.train_stage3_teacher import MODEL_ARGUMENTS, choose_device


def masked_kl_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute masked token-level `KL(teacher || student)`."""
    teacher_probs = F.softmax(teacher_logits.detach(), dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits.detach(), dim=-1)
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    kl_per_token = torch.sum(teacher_probs * (teacher_log_probs - student_log_probs), dim=-1)
    denom = mask.sum().clamp_min(1.0)
    return (kl_per_token * mask).sum() / denom


def masked_kl_and_ce_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused masked `0.5 * KL(teacher || student) + 0.5 * CE` on active tokens only."""
    vocab = student_logits.size(-1)
    flat_mask = mask.reshape(-1)
    denom = flat_mask.sum().clamp_min(1.0)
    active_idx = torch.nonzero(flat_mask != 0, as_tuple=True)[0]
    if active_idx.numel() == 0:
        zero = 0.0 * student_logits.sum()
        return zero, zero.detach(), zero.detach()

    s_active = student_logits.reshape(-1, vocab).index_select(0, active_idx)
    t_active = teacher_logits.detach().reshape(-1, vocab).index_select(0, active_idx)
    tgt_active = targets.reshape(-1).index_select(0, active_idx)
    w_active = flat_mask.index_select(0, active_idx)

    teacher_log_probs = F.log_softmax(t_active, dim=-1)
    teacher_probs = teacher_log_probs.exp()
    student_log_probs = F.log_softmax(s_active, dim=-1)

    kl_per_tok = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)
    ce_per_tok = -student_log_probs.gather(-1, tgt_active.unsqueeze(-1)).squeeze(-1)
    total_loss = (0.5 * (kl_per_tok + ce_per_tok) * w_active).sum() / denom
    with torch.no_grad():
        kl_loss = (kl_per_tok * w_active).sum() / denom
        ce_loss = (ce_per_tok * w_active).sum() / denom
    return total_loss, kl_loss, ce_loss


def learning_rate_at_step(step: int, total_steps: int, peak_lr: float = 1.5e-3, min_lr: float = 1.5e-4) -> float:
    warmup = max(1, total_steps // 10)
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def load_stage3_final_config(config_path: Path) -> Stage3Config:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    cfg_dict = dict(raw["config"])
    cfg_dict["layer_types"] = tuple(cfg_dict["layer_types"])
    return Stage3Config(**cfg_dict)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--student-config",
        type=Path,
        default=REPOSITORY_ROOT / "train/configs/stage3_final.json",
    )
    parser.add_argument(
        "--warmstart-checkpoint",
        type=Path,
        default=REPOSITORY_ROOT / "build/S3-T17/winner_checkpoint.pt",
    )
    parser.add_argument(
        "--teacher-checkpoint",
        type=Path,
        default=REPOSITORY_ROOT / "build/S3-T18/teacher_chat.pt",
    )
    parser.add_argument(
        "--output-checkpoint",
        type=Path,
        default=REPOSITORY_ROOT / "build/S3-T19/student_best.pt",
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=REPOSITORY_ROOT / "experiments/E033_student_distillation",
    )
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--calc-loss-weight", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--train-data", type=Path, default=None, help="chat jsonl to train on (default: the arithmetic pivot file); the tool-use data is datasets/stage3_tool_train/train_v1.jsonl")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = choose_device()
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))

    stories_dir = REPOSITORY_ROOT / "datasets/stage3_tok_v1"
    story_train = np.memmap(stories_dir / "train_tokens_uint16.bin", dtype="<u2", mode="r")
    story_valid = np.memmap(stories_dir / "valid_tokens_uint16.bin", dtype="<u2", mode="r")

    chat_dir = REPOSITORY_ROOT / "datasets/stage3_chat"
    chat_train = load_encoded_chat_jsonl(args.train_data or chat_dir / "train/chat_train_45tok.jsonl", processor, max_seq_len=128)
    chat_train, selection_examples = split_selection_rows_out_of_training(chat_train)
    eval_general = load_encoded_chat_jsonl(chat_dir / "eval/general_45tok.jsonl", processor, max_seq_len=128)
    eval_recall = load_encoded_chat_jsonl(chat_dir / "eval/name_recall_45tok.jsonl", processor, max_seq_len=128)
    eval_calc = load_encoded_chat_jsonl(chat_dir / "eval/calc_45tok.jsonl", processor, max_seq_len=128)
    eval_all = eval_general + eval_recall + eval_calc
    arithmetic_eval = load_encoded_chat_jsonl(chat_dir / "arithmetic/arith_unit_eval.jsonl", processor, max_seq_len=128)

    # Load frozen teacher
    teacher_saved = torch.load(args.teacher_checkpoint, map_location=device, weights_only=False)
    t_args = teacher_saved.get("model_arguments", MODEL_ARGUMENTS)
    base_teacher = Transformer(ModelArgs(**t_args)).to(device)
    base_teacher.load_state_dict(teacher_saved["model_state_dict"])
    base_teacher.eval()
    for p in base_teacher.parameters():
        p.requires_grad_(False)
    teacher = TeacherSequenceWrapper(base_teacher).to(device)
    teacher.eval()

    # Load student
    student_cfg = load_stage3_final_config(args.student_config)
    student = Stage3LanguageModel(student_cfg).to(device)
    if args.warmstart_checkpoint.is_file():
        ws = torch.load(args.warmstart_checkpoint, map_location=device, weights_only=False)
        student.load_state_dict(ws["model_state_dict"], strict=True)
        # Unfreeze shifts for the first half of distillation, then freeze halfway
        for module in student.modules():
            if hasattr(module, "frozen_shift"):
                module.frozen_shift.fill_(-1)

    param_count = sum(p.numel() for p in student.parameters())
    optimizer = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=0.04)

    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.experiment_dir.mkdir(parents=True, exist_ok=True)

    started_at = time.time()
    initial_bot_loss = evaluate_bot_token_loss(student, eval_all, seq_len=student_cfg.max_seq_len, device=device)
    initial_story_loss = evaluate_story_validation_loss(
        student, story_valid, seq_len=student_cfg.max_seq_len, batch_size=args.batch_size, num_batches=12, device=device
    )
    initial_arithmetic = evaluate_arithmetic_eval_metrics(student, arithmetic_eval, processor, device=device)

    torch.save(
        {
            "arm_name": "distilled_stage3_final",
            "config": student_cfg.to_dict(),
            "model_state_dict": student.state_dict(),
            "bot_token_loss": initial_bot_loss,
            "story_validation_loss": initial_story_loss,
            "iteration": 0,
        },
        args.output_checkpoint,
    )

    best_selection_key = (-1, -1.0, -float("inf"))  # (shifts_frozen, expression accuracy, -loss) on held-out TRAINING rows

    history: list[dict[str, float | int]] = [
        {
            "iteration": 0,
            "train_total_loss": round(initial_bot_loss, 4),
            "train_ce_loss": round(initial_bot_loss, 4),
            "train_kl_loss": 0.0,
            "eval_bot_loss": round(initial_bot_loss, 4),
            "arith_eval_bot_loss": round(initial_arithmetic["overall"]["bot_token_loss"], 4),
            "story_val_loss": round(initial_story_loss, 4),
            "shifts_frozen": 0,
            "elapsed_sec": round(time.time() - started_at, 2),
        }
    ]

    shifts_frozen = 0
    story_period = 16 if args.train_data is not None else 4
    for step in range(args.iterations):
        if step == args.iterations // 2:
            student.freeze_all_power_of_two_shifts()
            shifts_frozen = 1

        lr = learning_rate_at_step(step, args.iterations)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Story windows vs chat windows (bot-turn masked, zero loss on <calc> results)
        if step % story_period == 0:
            inp, tgt, msk = sample_story_batch(
                story_train, args.batch_size, student_cfg.max_seq_len, rng, device
            )
        else:
            inp, tgt, msk = sample_chat_batch(
                chat_train, args.batch_size, student_cfg.max_seq_len, rng, device
            )

        with torch.inference_mode(), torch.amp.autocast(
            device_type=inp.device.type, dtype=torch.float16
        ):
            t_logits = teacher(inp).float()
        s_logits = student(inp)
        if args.calc_loss_weight != 1.0:
            in_calc_span = ((inp == 6).cumsum(dim=1) - (inp == 7).cumsum(dim=1)) > 0
            calc_weight = torch.where(in_calc_span | (tgt == 7), args.calc_loss_weight, 1.0)
            msk = msk * calc_weight
        total_loss, kl_loss, ce_loss = masked_kl_and_ce_loss(s_logits, t_logits, tgt, msk)

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()

        step_num = step + 1
        if step_num % args.eval_every == 0 or step_num == args.iterations:
            if step_num == args.iterations:
                student.freeze_all_power_of_two_shifts()
                shifts_frozen = 1
            eval_bot = evaluate_bot_token_loss(student, eval_all, seq_len=student_cfg.max_seq_len, device=device)
            arith_bot = evaluate_bot_token_loss(student, arithmetic_eval, seq_len=student_cfg.max_seq_len, device=device)
            if args.train_data is not None:
                sel_loss = evaluate_bot_token_loss(student, selection_examples, seq_len=student_cfg.max_seq_len, device=device)
                selection_key = (shifts_frozen, 0.0, -sel_loss)
            else:
                selection = evaluate_arithmetic_eval_metrics(student, selection_examples, processor, device=device)
                selection_key = (shifts_frozen, selection["overall"]["calc_answer_accuracy"], -selection["overall"]["bot_token_loss"])
            story_val = evaluate_story_validation_loss(
                student,
                story_valid,
                seq_len=student_cfg.max_seq_len,
                batch_size=args.batch_size,
                num_batches=12,
                device=device,
            )
            rec = {
                "iteration": step_num,
                "train_total_loss": round(float(total_loss.detach().cpu().item()), 4),
                "train_ce_loss": round(float(ce_loss.detach().cpu().item()), 4),
                "train_kl_loss": round(float(kl_loss.detach().cpu().item()), 4),
                "eval_bot_loss": round(eval_bot, 4),
                "arith_eval_bot_loss": round(arith_bot, 4),
                "selection_expression_accuracy": round(selection_key[1], 4),
                "selection_bot_loss": round(-selection_key[2], 4),
                "story_val_loss": round(story_val, 4),
                "shifts_frozen": shifts_frozen,
                "elapsed_sec": round(time.time() - started_at, 2),
            }
            history.append(rec)
            if selection_key > best_selection_key:
                best_selection_key = selection_key
                was_frozen = shifts_frozen == 1
                if not was_frozen:
                    student.freeze_all_power_of_two_shifts()
                torch.save(
                    {
                        "arm_name": "distilled_stage3_final",
                        "config": student_cfg.to_dict(),
                        "model_state_dict": {k: v.detach().cpu().clone() for k, v in student.state_dict().items()},
                        "bot_token_loss": eval_bot,
                        "selection_expression_accuracy": selection_key[1],
                        "selection_bot_loss": -selection_key[2],
                        "story_validation_loss": story_val,
                        "iteration": step_num,
                    },
                    args.output_checkpoint,
                )
                if not was_frozen:
                    for mod in student.modules():
                        if hasattr(mod, "frozen_shift"):
                            mod.frozen_shift.fill_(-1)

    best_saved = torch.load(args.output_checkpoint, map_location=device, weights_only=False)
    student.load_state_dict(best_saved["model_state_dict"])
    student.freeze_all_power_of_two_shifts()

    final_bot_loss = evaluate_bot_token_loss(student, eval_all, seq_len=student_cfg.max_seq_len, device=device)
    final_story_loss = evaluate_story_validation_loss(
        student, story_valid, seq_len=student_cfg.max_seq_len, batch_size=args.batch_size, num_batches=12, device=device
    )
    free_metrics = evaluate_free_running_chat_metrics(
        student, eval_general, eval_recall, eval_calc, processor, device=device
    )
    arithmetic_final = evaluate_arithmetic_eval_metrics(
        student, arithmetic_eval, processor, device=device, keep_records=True
    )
    elapsed_sec = round(time.time() - started_at, 2)

    # Save enriched checkpoint with free_metrics
    best_saved["bot_token_loss"] = final_bot_loss
    best_saved["story_validation_loss"] = final_story_loss
    best_saved["free_metrics"] = free_metrics
    torch.save(best_saved, args.output_checkpoint)

    summary = {
        "status": "done",
        "device": device,
        "parameter_count": param_count,
        "iterations": args.iterations,
        "batch_size": args.batch_size,
        "initial_bot_token_loss": round(initial_bot_loss, 4),
        "best_bot_token_loss": round(final_bot_loss, 4),
        "story_validation_loss": round(final_story_loss, 4),
        "free_metrics": {k: round(float(v), 4) for k, v in free_metrics.items()},
        "arithmetic_initial": initial_arithmetic["overall"],
        "arithmetic_final": arithmetic_final["overall"],
        "arithmetic_final_per_category": arithmetic_final["per_category"],
        "elapsed_sec": elapsed_sec,
        "checkpoint": str(args.output_checkpoint),
    }
    (args.output_checkpoint.parent / "DONE").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.experiment_dir / "arithmetic_eval_records.jsonl").open("w", encoding="utf-8") as handle:
        for record in arithmetic_final["records"]:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    with (args.experiment_dir / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "iteration",
                "train_total_loss",
                "train_ce_loss",
                "train_kl_loss",
                "eval_bot_loss",
                "arith_eval_bot_loss",
                "selection_expression_accuracy",
                "selection_bot_loss",
                "story_val_loss",
                "shifts_frozen",
                "elapsed_sec",
            ],
        )
        writer.writeheader()
        writer.writerows(history)

    (args.experiment_dir / "configuration.json").write_text(
        json.dumps(
            {
                "experiment_id": "E033_student_distillation",
                "label": "[host]",
                "seed": args.seed,
                "device": device,
                "student_config": student_cfg.to_dict(),
                "parameter_count": param_count,
                "teacher_checkpoint": str(args.teacher_checkpoint),
                "warmstart_checkpoint": str(args.warmstart_checkpoint),
                "output_checkpoint": str(args.output_checkpoint),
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

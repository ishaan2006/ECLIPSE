"""E040b n-gram weighted student fine-tuning, one 300-step arm [host]."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from reference.stage3_calc_evaluator import evaluate_expression_or_error
from tools.ffn_observatory.research.constrained_decoding import allowed_numbers
from tools.ffn_observatory.research.e039_run import generate_constrained_shipped
from tools.ffn_observatory.research.selection_baseline import (
    answer_correct_from_reply_ids,
)
from train.distill_stage3_student import learning_rate_at_step, load_stage3_final_config, masked_kl_divergence
from train.e040_weights import repetition_weight_from_prior_occurrences
from train.finetune_stage3_teacher_chat import TeacherSequenceWrapper
from train.stage3_dataset import (
    CALC_CLOSE_ID,
    CALC_OPEN_ID,
    DEFAULT_TOKENIZER_PATH,
    END_TOKEN_ID,
    build_prompt_before_last_bot_turn,
    classify_first_calc_expression,
    encode_calc_result_tokens,
    evaluate_bot_token_loss,
    evaluate_story_validation_loss,
    gold_calc_result_from_reply,
    load_encoded_chat_jsonl,
    sample_chat_batch,
    sample_story_batch,
    split_selection_rows_out_of_training,
)
from train.stage3_model import Stage3LanguageModel
from train.train_stage3_teacher import MODEL_ARGUMENTS, choose_device

OUT = ROOT / "experiments/E040b"
CHECKPOINT = ROOT / "build/S3-T19b/student_best.pt"
TEACHER_CKPT = ROOT / "build/S3-T18b/teacher_chat.pt"
STORY = ROOT / "datasets/stage3_tok_v1"
CHAT = ROOT / "datasets/stage3_chat"
N = 3
FLOOR = 0.2
STEPS = 300
BATCH = 16
PEAK = 3.75e-4
MIN = 3.75e-5
PLAN_CONSTANTS = (1000, 60, 100, 12, 3, 7, 16, 24, 36, 5280, 3600, 168, 365, 10, 2)


def weighted_ce(logits, targets, mask, weights):
    per = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").reshape_as(
        targets
    )
    w = weights * mask
    return (per * w).sum() / w.sum().clamp_min(1.0)


def observe_selection(model, rows, processor, device):
    pieces = {i: processor.decode([i]) for i in range(processor.get_piece_size())}
    pieces[CALC_OPEN_ID] = "<calc>"
    pieces[CALC_CLOSE_ID] = "</calc>"
    model.eval()
    outs = []

    def logits_fn(ctx):
        with torch.no_grad():
            return model(torch.tensor([ctx[-128:]], dtype=torch.long, device=device))[0, -1].float().cpu().numpy()

    for i, ex in enumerate(rows):
        prompt, gold = build_prompt_before_last_bot_turn(ex.raw_conversation, processor)
        users = " ".join(t["text"] for t in ex.raw_conversation["turns"] if t["role"] == "user")
        allowed = allowed_numbers(users, constants=tuple(str(c) for c in PLAN_CONSTANTS))
        outcome = generate_constrained_shipped(
            logits_fn,
            prompt_ids=prompt,
            pieces=pieces,
            allowed=allowed,
            inject=lambda x: encode_calc_result_tokens(x, processor),
            evaluate=evaluate_expression_or_error,
            open_token=CALC_OPEN_ID,
            close_token=CALC_CLOSE_ID,
            end_token=END_TOKEN_ID,
            max_new_tokens=45,
        )
        gres = gold_calc_result_from_reply(gold)
        correct = answer_correct_from_reply_ids(processor, outcome["generated"], gres)
        cls = classify_first_calc_expression(processor, outcome["generated"])
        outs.append(
            {
                "row_id": f"sel{i:03d}",
                "correct": bool(correct),
                "gold_result": gres,
                "expression": cls.get("expression"),
                "category": ex.category,
                "fallbacks": len(outcome["fallbacks"]),
                "decisions": outcome["decision_steps"],
            }
        )
    model.train()
    return outs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-control", action="store_true")
    args = parser.parse_args()
    run_out = OUT / "random_control" if args.random_control else OUT
    run_out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261112)
    rng = np.random.default_rng(20261112)
    weight_rng = np.random.default_rng(99118)
    device = choose_device()
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    chat_train = load_encoded_chat_jsonl(CHAT / "train/chat_train_45tok.jsonl", processor, max_seq_len=128)
    chat_train, selection = split_selection_rows_out_of_training(chat_train)
    stories_train = np.memmap(STORY / "train_tokens_uint16.bin", dtype="<u2", mode="r")
    stories_valid = np.memmap(STORY / "valid_tokens_uint16.bin", dtype="<u2", mode="r")
    eval_general = load_encoded_chat_jsonl(CHAT / "eval/general_45tok.jsonl", processor, max_seq_len=128)
    eval_recall = load_encoded_chat_jsonl(CHAT / "eval/name_recall_45tok.jsonl", processor, max_seq_len=128)
    eval_calc = load_encoded_chat_jsonl(CHAT / "eval/calc_45tok.jsonl", processor, max_seq_len=128)
    eval_all = eval_general + eval_recall + eval_calc
    cfg = load_stage3_final_config(ROOT / "train/configs/stage3_final.json")
    student = Stage3LanguageModel(cfg).to(device)
    saved = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    student.load_state_dict(saved["model_state_dict"], strict=True)
    student.freeze_all_power_of_two_shifts()
    teacher_saved = torch.load(TEACHER_CKPT, map_location=device, weights_only=False)
    targs = teacher_saved.get("model_arguments", MODEL_ARGUMENTS)
    from model import ModelArgs, Transformer

    teacher_base = Transformer(ModelArgs(**targs)).to(device)
    teacher_base.load_state_dict(teacher_saved["model_state_dict"])
    teacher_base.eval()
    for p in teacher_base.parameters():
        p.requires_grad_(False)
    teacher = TeacherSequenceWrapper(teacher_base).to(device).eval()
    optimizer = torch.optim.AdamW(student.parameters(), lr=PEAK, weight_decay=0.04)
    history = Counter()
    csvrows = []
    selection_runs = {}
    started = time.time()
    best = None
    # Record initial incumbent under constrained shipped decode.
    for step in range(STEPS + 1):
        if step:
            lr = learning_rate_at_step(step - 1, STEPS, PEAK, MIN)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            if step % 4 == 0:
                inp, tgt, mask = sample_story_batch(stories_train, BATCH, cfg.max_seq_len, rng, device)
            else:
                inp, tgt, mask = sample_chat_batch(chat_train, BATCH, cfg.max_seq_len, rng, device)
            # Each sequence contributes n-grams to history only after its update; masked positions keep unit weight.
            weight = np.ones(tuple(tgt.shape), dtype=np.float32)
            for b in range(tgt.shape[0]):
                seq = tgt[b].detach().cpu().tolist()
                m = mask[b].detach().cpu().tolist()
                for pos, tok in enumerate(seq):
                    if not m[pos]:
                        continue
                    if pos >= N - 1:
                        ng = tuple(int(v) for v in seq[pos - N + 1 : pos + 1])
                        f = history[ng]
                        weight[b, pos] = repetition_weight_from_prior_occurrences(f, FLOOR)
                # history is target sequence only; track eligible masked ngrams
                for pos in range(N - 1, len(seq)):
                    if all(m[pos - N + 1 : pos + 1]):
                        history[tuple(int(v) for v in seq[pos - N + 1 : pos + 1])] += 1
            if args.random_control:
                active = np.argwhere(mask.detach().cpu().numpy() != 0)
                values = np.asarray([weight[b, t] for b, t in active])
                weight_rng.shuffle(values)
                for (b, t), value in zip(active, values):
                    weight[b, t] = value
            w = torch.tensor(weight, dtype=torch.float32, device=device)
            with torch.no_grad():
                tlog = teacher(inp)
            slog = student(inp)
            cel = weighted_ce(slog, tgt, mask, w)
            kl = masked_kl_divergence(slog, tlog, mask)
            loss = 0.5 * cel + 0.5 * kl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
        if step % 50 == 0:
            sel = observe_selection(student, selection, processor, device)
            count = sum(r["correct"] for r in sel)
            selection_runs[str(step)] = sel
            story = evaluate_story_validation_loss(
                student, stories_valid, seq_len=cfg.max_seq_len, batch_size=BATCH, num_batches=12, device=device
            )
            row = {
                "iteration": step,
                "selection_correct_rows": count,
                "selection_rows": len(sel),
                "weighted_ce_loss": float(cel.detach().cpu()) if step else None,
                "story_val_loss": story,
                "elapsed_sec": round(time.time() - started, 2),
                "checkpoint_label": "[host]",
            }
            csvrows.append(row)
            if best is None or count > best[0]:
                best = (count, step)
                torch.save(
                    {"model_state_dict": student.state_dict(), "iteration": step, "selection_correct_rows": count},
                    run_out / "candidate.pt",
                )
            print(json.dumps(row), flush=True)
    # drift: story loss and existing 45-token loss only; do not read 150-row eval.
    best_saved = torch.load(run_out / "candidate.pt", map_location=device, weights_only=False)
    student.load_state_dict(best_saved["model_state_dict"])
    student.freeze_all_power_of_two_shifts()
    loss45 = evaluate_bot_token_loss(student, eval_all, seq_len=cfg.max_seq_len, device=device)
    story = evaluate_story_validation_loss(
        student, stories_valid, seq_len=cfg.max_seq_len, batch_size=BATCH, num_batches=12, device=device
    )
    with (run_out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csvrows[0]))
        w.writeheader()
        w.writerows(csvrows)
    (run_out / "selection_by_step.json").write_text(json.dumps(selection_runs, indent=2) + "\n")
    (run_out / "training_summary.json").write_text(
        json.dumps(
            {
                "label": "[host]",
                "random_control": args.random_control,
                "control_hypothesis": "experiments/E040b/control_hypothesis.md" if args.random_control else None,
                "device": device,
                "iterations": STEPS,
                "n": N,
                "floor": FLOOR,
                "peak_lr": PEAK,
                "minimum_lr": MIN,
                "best_selection": best,
                "45_token_loss": loss45,
                "story_loss": story,
                "elapsed_sec": time.time() - started,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

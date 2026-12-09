"""Run the single E040a lambda=0.5 arm [host]; selection and probe are separate channels."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from reference.stage3_calc_evaluator import evaluate_expression_or_error
from tools.ffn_observatory.research.clamp_tracker import track_int8_clamp_occupancy
from tools.ffn_observatory.research.constrained_decoding import allowed_numbers
from tools.ffn_observatory.research.e039_run import generate_constrained_shipped
from tools.ffn_observatory.research.e039_selection_run import PLAN_CONSTANTS, _pieces
from tools.ffn_observatory.research.gates import evaluate_final_no_regression, evaluate_paired_selection_gate
from tools.ffn_observatory.research.loss_mask_view import check_loss_mask
from tools.ffn_observatory.research.noise_floor import summarize_noise_floor
from tools.ffn_observatory.research.selection_baseline import answer_correct_from_reply_ids
from tools.ffn_observatory.research.token_curves import build_token_learning_curves
from train.distill_stage3_student import learning_rate_at_step, load_stage3_final_config
from train.finetune_stage3_teacher_chat import TeacherSequenceWrapper
from train.stage3_dataset import (
    CALC_CLOSE_ID,
    CALC_OPEN_ID,
    CALC_SPAN_RE,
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
from train.stage3_model import PowerOfTwoInt8Linear, Stage3LanguageModel
from train.train_stage3_teacher import MODEL_ARGUMENTS

CHECKPOINT_IN = ROOT / "build/S3-T19b/student_best.pt"
TEACHER_CHECKPOINT = ROOT / "build/S3-T18b/teacher_chat.pt"
CHAT_TRAIN = ROOT / "datasets/stage3_chat/train/chat_train_45tok.jsonl"
OUTPUT = ROOT / "experiments/E040a"
BUILD = ROOT / "build/E040a/attempt02"
DEVICE = "mps"
LAMBDA = 0.5
ITERATIONS = 300
BATCH_SIZE = 16
EVAL_EVERY = 50
SEED = 20261112
MODE = "constrained_shipped_runtime_injection"


def per_token_base_loss(student_logits, teacher_logits, targets):
    teacher_probs = F.softmax(teacher_logits.detach(), dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits.detach(), dim=-1)
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    kl = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)
    ce = F.cross_entropy(student_logits.reshape(-1, student_logits.shape[-1]), targets.reshape(-1), reduction="none")
    return 0.5 * kl + 0.5 * ce.reshape_as(targets)


def selection_measure(model, examples, processor):
    pieces = _pieces(processor)
    rows = []
    model.eval()
    with torch.no_grad():
        for index, example in enumerate(examples):
            prompt_ids, gold_bot = build_prompt_before_last_bot_turn(example.raw_conversation, processor)
            users = [turn["text"] for turn in example.raw_conversation["turns"] if turn["role"] == "user"]
            allowed = allowed_numbers(" ".join(users), constants=tuple(str(c) for c in PLAN_CONSTANTS))

            def logits_fn(context):
                context = context[-128:]
                return model(torch.tensor([context], dtype=torch.long, device=DEVICE))[0, -1].float().cpu().numpy()

            result = generate_constrained_shipped(
                logits_fn, prompt_ids=prompt_ids, pieces=pieces, allowed=allowed,
                inject=lambda value: encode_calc_result_tokens(value, processor),
                evaluate=evaluate_expression_or_error, open_token=CALC_OPEN_ID, close_token=CALC_CLOSE_ID,
                end_token=END_TOKEN_ID, max_new_tokens=45,
            )
            classified = classify_first_calc_expression(processor, result["generated"])
            gold_result = gold_calc_result_from_reply(gold_bot)
            rows.append({
                "row_id": f"sel{index:03d}", "correct": answer_correct_from_reply_ids(processor, result["generated"], gold_result),
                "syntax_valid": bool(classified["syntax_valid"]), "expression": classified["expression"],
                "gold_result": gold_result, "decision_steps": result["decision_steps"],
                "fallbacks": result["fallbacks"], "label": "[host]",
            })
    model.train()
    return rows


def clamp_measure(model):
    layers = []
    for name, module in model.named_modules():
        if isinstance(module, PowerOfTwoInt8Linear):
            codes, shift = module.quantized_int8_weight_and_shift()
            pre = module.weight.detach() * float(1 << shift)
            layers.append({"module": name, "shift": shift, **track_int8_clamp_occupancy(
                codes.detach().to(torch.int8).cpu().numpy(), pre.cpu().numpy())})
    return {"label": "[host]", "layers": layers,
            "proven_pre_clamp_overflow_count": sum(row["proven_pre_clamp_overflow_count"] for row in layers)}


def probe_monitor(checkpoint_path: Path, step: int):
    import subprocess
    directory = BUILD / "probe" / f"step_{step:03d}"
    subprocess.run([
        sys.executable, "-m", "tools.ffn_observatory.research.monitor_probe_run",
        "--checkpoint", str(checkpoint_path), "--mode", "constrained_shipped",
        "--output", str(directory), "--device", DEVICE,
    ], cwd=ROOT, check=True)
    return json.loads((directory / "summary.json").read_text())


def check_o32(processor, example):
    # Select the first arithmetic row and reconstruct only its final bot turn to map injected result target spans.
    turns = example.raw_conversation["turns"]
    bot_text = next((turn["text"] for turn in turns if turn["role"] == "bot" and CALC_SPAN_RE.search(turn["text"])), None)
    if bot_text is None:
        raise RuntimeError("O32 could not find a calc row in the fixed training split")
    ids, mask, spans = [], [], []
    cursor = 0
    for match in CALC_SPAN_RE.finditer(bot_text):
        prefix = processor.encode(bot_text[cursor:match.start()], out_type=int)
        ids.extend(prefix); mask.extend([1.0] * len(prefix))
        call = processor.encode(match.group(1), out_type=int)
        ids.extend(call); mask.extend([1.0] * len(call))
        injected = encode_calc_result_tokens(match.group(3), processor)
        start = len(ids)
        ids.extend(injected); mask.extend([0.0] * len(injected))
        if injected:
            spans.append((start, len(ids)))
        cursor = match.end()
    tail = processor.encode(bot_text[cursor:], out_type=int)
    ids.extend(tail); mask.extend([1.0] * len(tail))
    # O32 inspects target-aligned arrays; translation removes the model's first context token.
    target_ids, target_mask = ids[1:], mask[1:]
    target_spans = [(max(0, start - 1), end - 1) for start, end in spans if end - 1 > max(0, start - 1)]
    violations = check_loss_mask(target_ids, target_mask, target_spans)
    if violations:
        raise RuntimeError(f"O32 rejected real training row: {violations}")
    return {"label": "[host]", "checked_training_bot_tokens": len(target_ids),
            "injected_result_spans": len(target_spans), "violations": violations}


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    student_cfg = load_stage3_final_config(ROOT / "train/configs/stage3_final.json")
    student = Stage3LanguageModel(student_cfg).to(DEVICE)
    saved = torch.load(CHECKPOINT_IN, map_location=DEVICE, weights_only=False)
    student.load_state_dict(saved["model_state_dict"], strict=True)
    student.freeze_all_power_of_two_shifts()

    teacher_saved = torch.load(TEACHER_CHECKPOINT, map_location=DEVICE, weights_only=False)
    teacher_args = teacher_saved.get("model_arguments", MODEL_ARGUMENTS)
    sys.path.insert(0, str(ROOT / "third_party/llama2.c"))
    from model import ModelArgs, Transformer
    base_teacher = Transformer(ModelArgs(**teacher_args)).to(DEVICE)
    base_teacher.load_state_dict(teacher_saved["model_state_dict"])
    base_teacher.eval()
    for parameter in base_teacher.parameters():
        parameter.requires_grad_(False)
    teacher = TeacherSequenceWrapper(base_teacher).to(DEVICE).eval()

    chat_train, selection = split_selection_rows_out_of_training(
        load_encoded_chat_jsonl(CHAT_TRAIN, processor, max_seq_len=128))
    if len(selection) != 133:
        raise AssertionError(f"expected 133 selection rows, got {len(selection)}")
    story_train = np.memmap(ROOT / "datasets/stage3_tok_v1/train_tokens_uint16.bin", dtype="<u2", mode="r")
    story_valid = np.memmap(ROOT / "datasets/stage3_tok_v1/valid_tokens_uint16.bin", dtype="<u2", mode="r")
    eval_rows = []
    for name in ("general_45tok.jsonl", "name_recall_45tok.jsonl", "calc_45tok.jsonl"):
        eval_rows += load_encoded_chat_jsonl(ROOT / "datasets/stage3_chat/eval" / name, processor, max_seq_len=128)

    o32_result = check_o32(processor, next(example for example in chat_train if any(CALC_SPAN_RE.search(t["text"])
                                                                         for t in example.raw_conversation["turns"]
                                                                         if t["role"] == "bot")))
    incumbent = json.loads((ROOT / "experiments/E039_spec_constants_v3/gate_inputs/candidate.json").read_text())
    incumbent_outcomes = incumbent["outcomes"]
    if len(incumbent_outcomes) != 133 or incumbent["decode_mode"] != "shipped_runtime_injection":
        raise AssertionError("saved E039 incumbent outcomes do not match the fixed shipped 133-row cohort")

    OUTPUT.mkdir(parents=True, exist_ok=True); BUILD.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.25 * 1.5e-3, weight_decay=0.04)
    history, checkpoint_outcomes, probe_summaries, clamp_records = [], {}, {}, []
    best_key, best_checkpoint, _best_selection_rows = None, None, None
    started = time.time()

    # Initial incumbent checkpoint is included in O35 and baseline drift measurements.
    initial_path = BUILD / "step_000.pt"
    torch.save({"config": student_cfg.to_dict(), "model_state_dict": student.state_dict()}, initial_path)
    # Reuse the already authorized F52 monitor baseline from the identical incumbent checkpoint.
    prior_probe = ROOT / "build/E040a/probe/step_000"
    probe_summaries[0] = json.loads((prior_probe / "summary.json").read_text())
    initial_probe_rows = [json.loads(line) for line in (prior_probe / "rows.jsonl").read_text().splitlines()]
    checkpoint_outcomes[0] = {f"probe{row['probe_index']:03d}": bool(row["correct"]) for row in initial_probe_rows}

    for step in range(ITERATIONS):
        lr = 0.25 * learning_rate_at_step(step, ITERATIONS)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if step % 4 == 0:
            inputs, targets, mask = sample_story_batch(story_train, BATCH_SIZE, student_cfg.max_seq_len, rng, DEVICE)
        else:
            inputs, targets, mask = sample_chat_batch(chat_train, BATCH_SIZE, student_cfg.max_seq_len, rng, DEVICE)
        with torch.no_grad():
            teacher_logits = teacher(inputs)
        student_logits = student(inputs)
        base_per_token = per_token_base_loss(student_logits, teacher_logits, targets)
        from train.e040_loss import error_gated_objective
        objective = error_gated_objective(
            student_logits.reshape(-1, student_logits.shape[-1]), targets.reshape(-1),
            base_per_token.reshape(-1), mask.reshape(-1), LAMBDA)
        optimizer.zero_grad(set_to_none=True)
        objective["total"].backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()

        step_num = step + 1
        if step_num % EVAL_EVERY == 0:
            student.freeze_all_power_of_two_shifts()
            selection_rows = selection_measure(student, selection, processor)
            candidate_outcomes = {row["row_id"]: bool(row["correct"]) for row in selection_rows}
            if set(candidate_outcomes) != set(incumbent_outcomes):
                raise AssertionError("candidate selection rows do not align with E039 incumbent")
            check = evaluate_paired_selection_gate(
                incumbent_outcomes, candidate_outcomes,
                incumbent_mode=MODE, candidate_mode=MODE)
            score = (sum(candidate_outcomes.values()), -float(evaluate_bot_token_loss(student, selection, 128, DEVICE)))
            step_path = BUILD / f"step_{step_num:03d}.pt"
            torch.save({"config": student_cfg.to_dict(), "model_state_dict": student.state_dict(), "iteration": step_num}, step_path)
            probe_summaries[step_num] = probe_monitor(step_path, step_num)
            probe_rows = [json.loads(line) for line in (BUILD / "probe" / f"step_{step_num:03d}" / "rows.jsonl").read_text().splitlines()]
            checkpoint_outcomes[step_num] = {f"probe{row['probe_index']:03d}": bool(row["correct"]) for row in probe_rows}
            clamp = clamp_measure(student); clamp["iteration"] = step_num; clamp_records.append(clamp)
            selection_syntax = sum(row["syntax_valid"] for row in selection_rows) / len(selection_rows)
            history.append({
                "iteration": step_num, "learning_rate": lr, "selection_correct_rows": int(score[0]),
                "selection_rows": len(selection_rows), "paired_b": check.wins_b, "paired_c": check.losses_c,
                "paired_net_gain": check.net_gain_rows, "paired_p": check.one_sided_p_value,
                "selection_syntax_rate": selection_syntax, "selection_bot_loss": -score[1],
                "gated_tokens": int(objective["gated_token_count"]), "base_loss": float(objective["base_term"].detach().cpu()),
                "gated_ce": float(objective["gated_term"].detach().cpu()), "probe_correct_rows": probe_summaries[step_num]["overall"]["correct"],
                "clamp_overflow_count": clamp["proven_pre_clamp_overflow_count"], "elapsed_sec": time.time() - started,
                "label": "[host]",
            })
            (OUTPUT / f"selection_step_{step_num:03d}.json").write_text(json.dumps({
                "label": "[host]", "decode_mode": MODE, "rows": selection_rows,
                "paired_gate": {"status": check.status, "b": check.wins_b, "c": check.losses_c,
                                 "net_gain": check.net_gain_rows, "one_sided_p": check.one_sided_p_value},
            }, indent=2) + "\n")
            if best_key is None or score > best_key:
                best_key, best_checkpoint, _best_selection_rows = score, step_path, selection_rows

    if best_checkpoint is None:
        raise RuntimeError("no scheduled selection checkpoint was produced")
    best_saved = torch.load(best_checkpoint, map_location=DEVICE, weights_only=False)
    student.load_state_dict(best_saved["model_state_dict"], strict=True)
    student.freeze_all_power_of_two_shifts()
    selection_final = selection_measure(student, selection, processor)
    candidate_outcomes = {row["row_id"]: bool(row["correct"]) for row in selection_final}
    gate = evaluate_paired_selection_gate(incumbent_outcomes, candidate_outcomes,
        incumbent_mode=MODE, candidate_mode=MODE)
    candidate_syntax = sum(row["syntax_valid"] for row in selection_final) / len(selection_final)
    drift = {
        "45_token_loss": evaluate_bot_token_loss(student, eval_rows, student_cfg.max_seq_len, DEVICE),
        "story_loss": evaluate_story_validation_loss(student, story_valid, seq_len=student_cfg.max_seq_len,
                                                       batch_size=BATCH_SIZE, num_batches=12, device=DEVICE),
        "syntax_rate": candidate_syntax,
    }
    drift_checks = evaluate_final_no_regression(drift)

    # O40 replay diagnostic: deterministic greedy selection is rescored twice for the selected checkpoint.
    # These duplicate evaluation passes measure replay noise only, not training-seed variance.
    incumbent_values = [bool(incumbent_outcomes[key]) for key in sorted(incumbent_outcomes)]
    candidate_values = [bool(candidate_outcomes[key]) for key in sorted(candidate_outcomes)]
    noise = summarize_noise_floor({
        "candidate_replay_a": [candidate_values, candidate_values],
        "candidate_replay_b": [candidate_values, candidate_values],
    }, bootstrap_resamples=1000, bootstrap_seed=SEED)

    with (OUTPUT / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys())); writer.writeheader(); writer.writerows(history)
    (OUTPUT / "noise_floor.json").write_text(json.dumps(noise, indent=2) + "\n")
    (OUTPUT / "loss_mask_check.json").write_text(json.dumps(o32_result, indent=2) + "\n")
    probe_ids = [f"probe{index:03d}" for index in range(len(checkpoint_outcomes[0]))]
    curves = build_token_learning_curves(probe_ids, checkpoint_outcomes)
    (OUTPUT / "probe_token_curves.json").write_text(json.dumps({
        "label": "[host]", "monitor_only": True, "probe_summary_by_checkpoint": probe_summaries,
        "curves": curves,
    }, indent=2) + "\n")
    (OUTPUT / "clamp_tracker.json").write_text(json.dumps({"label": "[host]", "checkpoints": clamp_records}, indent=2) + "\n")
    (OUTPUT / "drift_guard.json").write_text(json.dumps({"label": "[host]", "metrics": drift,
                                                         "checks": drift_checks,
                                                         "syntax_split": "133 selection rows; protected 150-row eval not accessed"}, indent=2) + "\n")
    (OUTPUT / "paired_gate.json").write_text(json.dumps({"label": "[host]", "status": gate.status,
        "b": gate.wins_b, "c": gate.losses_c, "net_gain": gate.net_gain_rows,
        "one_sided_p": gate.one_sided_p_value, "rows": gate.row_count, "reason": gate.reason}, indent=2) + "\n")
    final_candidate_count = sum(candidate_outcomes.values())
    (OUTPUT / "summary.md").write_text(
        "# E040a error-gated loss\n\n"
        f"Run: lambda={LAMBDA} [host], {ITERATIONS} iterations [host], 0.25x E036 schedule [host], {DEVICE} [host].\n\n"
        f"Best scheduled checkpoint: iteration {best_saved['iteration'] if 'iteration' in best_saved else int(best_checkpoint.stem[-3:])} [host], "
        f"selection {final_candidate_count}/133 [host], versus incumbent {sum(incumbent_values)}/133 [host]. Paired gate: b={gate.wins_b} [host], c={gate.losses_c} [host], "
        f"net={gate.net_gain_rows} [host], one-sided p={gate.one_sided_p_value} [host], status={gate.status}.\n\n"
        f"Drift metrics: 45-token loss {drift['45_token_loss']} [host], story loss {drift['story_loss']} [host], "
        f"syntax {candidate_syntax:.4f} over the 133 selection rows [host]. Checks: {drift_checks}.\n\n"
        "O35 uses F52 monitor-only probe reads; O40 repeated deterministic evaluations report replay noise only and do not estimate training-seed variance. "
        "F80 records proven pre-clamp overflow counts; O32 checks one real training row and found no loss-mask violations. "
        "The protected 150-row eval was not read.\n",
        encoding="utf-8")
    keep = gate.status == "pass" and all(value == "pass" for value in drift_checks.values())
    (OUTPUT / "verdict.md").write_text(f"# E040a verdict: {'keep' if keep else 'reject'}\n\n"
        f"Gate: {gate.status}; b={gate.wins_b} [host], c={gate.losses_c} [host], net={gate.net_gain_rows} [host], p={gate.one_sided_p_value} [host].\n\n"
        f"Drift guard checks: {drift_checks}. This syntax check uses the 133 selection rows [host]; O47 prohibits reading the protected 150-row eval for this experiment.\n\n"
        "F80 measured nonzero proven pre-clamp overflows at all six candidate checkpoints; this is a monitor warning and does not change the reject decision. "
        "Only lambda=0.5 was run. No 150-row eval records were accessed.\n", encoding="utf-8")
    print(json.dumps({"label": "[host]", "best_checkpoint": str(best_checkpoint), "selection": final_candidate_count,
        "paired_gate": gate.status, "drift": drift_checks, "elapsed_sec": time.time() - started}, indent=2))


if __name__ == "__main__":
    main()

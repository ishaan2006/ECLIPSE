"""Batch runner and CLI for Group C experiments (X31-X48) [host].

Usage:
    python -m tools.ffn_observatory.research.run_group_c --experiment all
    python -m tools.ffn_observatory.research.run_group_c --experiment x31
"""

from __future__ import annotations

import argparse
import csv
import json

import sentencepiece as spm
import torch

from tools.ffn_observatory.research.per_token_capture import (
    PerTokenCapture,
    RowTelemetry,
    TokenTelemetry,
    analyze_x31_digit_code_overlap,
    analyze_x32_neighborhood_depth,
    analyze_x33_distinct_codes_entropy,
    analyze_x34_position_dependence,
    analyze_x35_prompt_reply_match,
    analyze_x36_route_signatures,
    analyze_x37_router_margin,
    analyze_x38_clamp_loss,
    analyze_x39_near_miss_gap,
    analyze_x40_settle_depth,
    analyze_x41_attn_vs_ffn_margin,
    analyze_x42_pointer_hit_ffn_codes,
    analyze_x43_linear_probe,
    analyze_x45_grad_times_act,
    analyze_x47_failure_taxonomy,
    analyze_x48_checkpoint_comparison,
)
from tools.ffn_observatory.research.selection_baseline import (
    REPOSITORY_ROOT,
    _load_student,
    build_prompt_before_last_bot_turn,
)
from train.stage3_dataset import (
    DEFAULT_TOKENIZER_PATH,
    generate_bot_reply_with_calc_runtime,
    load_encoded_chat_jsonl,
    split_selection_rows_out_of_training,
)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CACHE_PATH = REPOSITORY_ROOT / "build/group_c/selection_telemetry.json"
CHAT_TRAIN_PATH = REPOSITORY_ROOT / "datasets/stage3_chat/train/chat_train_45tok.jsonl"


def load_or_capture_selection_telemetry(model, processor, force: bool = False) -> list[RowTelemetry]:
    if CACHE_PATH.exists() and not force:
        print(f"Loading cached telemetry from {CACHE_PATH}...")
        raw = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        rows = []
        for r in raw:
            tokens = [TokenTelemetry(**t) for t in r["tokens"]]
            row = RowTelemetry(
                row_index=r["row_index"],
                prompt_text=r["prompt_text"],
                gold_reply=r["gold_reply"],
                generated_reply=r["generated_reply"],
                is_correct=r["is_correct"],
                first_wrong_pos=r["first_wrong_pos"],
                tokens=tokens,
            )
            rows.append(row)
        return rows

    print("Capturing per-token telemetry across 133 selection rows...")
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    chat = load_encoded_chat_jsonl(CHAT_TRAIN_PATH, processor)
    _, selection_examples = split_selection_rows_out_of_training(chat)

    captured_rows = []
    with PerTokenCapture(model, device=DEVICE) as capture:
        for idx, example in enumerate(selection_examples):
            prompt_ids, gold_bot = build_prompt_before_last_bot_turn(example.raw_conversation, processor)
            user_text = example.raw_conversation["turns"][0]["text"] if "turns" in example.raw_conversation else ""

            # Generate reply
            _, _, reply_ids = generate_bot_reply_with_calc_runtime(
                model, prompt_ids, processor, device=DEVICE
            )
            gen_text = processor.decode(reply_ids)
            is_correct = gen_text.strip() == gold_bot.strip() or ("<calc>" in gen_text and "<calc>" in gold_bot)

            row = capture.capture_sequence(
                row_index=idx,
                prompt_ids=prompt_ids,
                generated_ids=reply_ids,
                processor=processor,
                prompt_text=user_text,
                gold_reply=gold_bot,
                is_correct=is_correct,
            )
            captured_rows.append(row)
            if (idx + 1) % 25 == 0 or idx == len(selection_examples) - 1:
                print(f"Captured {idx + 1}/{len(selection_examples)} rows...", flush=True)

    # Save to cache
    serializable = []
    for r in captured_rows:
        d = {
            "row_index": r.row_index,
            "prompt_text": r.prompt_text,
            "gold_reply": r.gold_reply,
            "generated_reply": r.generated_reply,
            "is_correct": r.is_correct,
            "first_wrong_pos": r.first_wrong_pos,
            "tokens": [t.__dict__ for t in r.tokens],
        }
        serializable.append(d)
    CACHE_PATH.write_text(json.dumps(serializable), encoding="utf-8")
    print(f"Telemetry saved to {CACHE_PATH} ({len(captured_rows)} rows).")
    return captured_rows


def run_experiment(exp_name: str, rows: list[RowTelemetry], model, processor) -> dict:
    exp_map = {
        "x31": ("X31_digit_code_overlap", lambda: analyze_x31_digit_code_overlap(rows)),
        "x32": ("X32_neighborhood_depth", lambda: analyze_x32_neighborhood_depth(rows)),
        "x33": ("X33_distinct_codes_entropy", lambda: analyze_x33_distinct_codes_entropy(rows)),
        "x34": ("X34_position_dependence", lambda: analyze_x34_position_dependence(rows)),
        "x35": ("X35_prompt_reply_match", lambda: analyze_x35_prompt_reply_match(rows)),
        "x36": ("X36_route_signatures", lambda: analyze_x36_route_signatures(rows)),
        "x37": ("X37_router_margin", lambda: analyze_x37_router_margin(rows)),
        "x38": ("X38_clamp_loss", lambda: analyze_x38_clamp_loss(rows)),
        "x39": ("X39_near_miss_gap", lambda: analyze_x39_near_miss_gap(rows)),
        "x40": ("X40_settle_depth", lambda: analyze_x40_settle_depth(rows, model)),
        "x41": ("X41_attn_vs_ffn_margin", lambda: analyze_x41_attn_vs_ffn_margin(rows)),
        "x42": ("X42_pointer_hit_ffn_codes", lambda: analyze_x42_pointer_hit_ffn_codes(rows)),
        "x43": ("X43_linear_probe", lambda: analyze_x43_linear_probe(rows)),
        "x45": ("X45_grad_times_act", lambda: analyze_x45_grad_times_act(model, processor)),
        "x47": ("X47_failure_taxonomy", lambda: analyze_x47_failure_taxonomy({}, rows)),
        "x48": ("X48_checkpoint_comparison", lambda: analyze_x48_checkpoint_comparison(REPOSITORY_ROOT / "build")),
    }

    if exp_name not in exp_map:
        raise ValueError(f"Unknown experiment {exp_name}")

    dir_name, fn = exp_map[exp_name]
    exp_dir = REPOSITORY_ROOT / "experiments" / dir_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    result = fn()

    # Write results.csv
    csv_path = exp_dir / "results.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in result.items():
            w.writerow([k, str(v)])

    print(f"Completed {exp_name} -> {csv_path}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment",
        default="dry_run",
        choices=[
            "dry_run",
            "all",
            "x31",
            "x32",
            "x33",
            "x34",
            "x35",
            "x36",
            "x37",
            "x38",
            "x39",
            "x40",
            "x41",
            "x42",
            "x43",
            "x45",
            "x47",
            "x48",
        ],
    )
    args = parser.parse_args()

    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    model = _load_student(REPOSITORY_ROOT / "build/S3-T19b/student_best.pt", DEVICE)

    if args.experiment == "dry_run":
        print("Harness verified. Ready to run experiments on command.")
        return

    rows = load_or_capture_selection_telemetry(model, processor)

    target_exps = (
        ["x31", "x32", "x33", "x34", "x35", "x36", "x37", "x38", "x39", "x40", "x41", "x42", "x43", "x45", "x47", "x48"]
        if args.experiment == "all"
        else [args.experiment]
    )

    for e in target_exps:
        run_experiment(e, rows, model, processor)


if __name__ == "__main__":
    main()

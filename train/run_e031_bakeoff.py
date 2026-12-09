"""S3-T16 (E031): Stage 3 three-arm architecture bake-off on PyTorch MPS.

Trains scaled-down QAT versions of:
  - `pure_attention`: 6 causal self-attention layers
  - `hybrid`: 5 minGRU layers + 1 causal self-attention layer (at layer 3)
  - `pure_recurrent`: 6 minGRU layers
All with width 256, 4 routed ReLU-squared experts (hidden 256), top-32 activation mask, and
class-factored 32x32 output head, equalized on estimated per-token ticks (`compiler/estimate_kernel_cycles.py`).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

from compiler.estimate_kernel_cycles import estimate_stage3_architecture_ticks_32k_per_token
from train.stage3_dataset import (
    DEFAULT_TOKENIZER_PATH,
    evaluate_bot_token_loss,
    evaluate_free_running_chat_metrics,
    evaluate_story_validation_loss,
    load_encoded_chat_jsonl,
    masked_cross_entropy_loss,
    sample_chat_batch,
    sample_story_batch,
)
from train.stage3_model import Stage3Config, Stage3LanguageModel

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
STORIES_TRAIN_BIN = REPOSITORY_ROOT / "datasets/stage3_tok_v1/train_tokens_uint16.bin"
STORIES_VALID_BIN = REPOSITORY_ROOT / "datasets/stage3_tok_v1/valid_tokens_uint16.bin"
CHAT_TRAIN_JSONL = REPOSITORY_ROOT / "datasets/stage3_chat/train/chat_train_45tok.jsonl"
EVAL_DIR = REPOSITORY_ROOT / "datasets/stage3_chat/eval"
EXPERIMENT_DIR = REPOSITORY_ROOT / "experiments/E031_architecture_bakeoff"
BUILD_DIR = REPOSITORY_ROOT / "build/S3-T16"

ARMS: dict[str, Stage3Config] = {
    "pure_attention": Stage3Config(
        num_layers=6,
        layer_types=("attn", "attn", "attn", "attn", "attn", "attn"),
        expert_count=4,
        top_k_mask=32,
        class_factored_head=True,
        qat=True,
    ),
    "hybrid": Stage3Config(
        num_layers=6,
        layer_types=("mingru", "mingru", "mingru", "attn", "mingru", "mingru"),
        expert_count=4,
        top_k_mask=32,
        class_factored_head=True,
        qat=True,
    ),
    "pure_recurrent": Stage3Config(
        num_layers=6,
        layer_types=("mingru", "mingru", "mingru", "mingru", "mingru", "mingru"),
        expert_count=4,
        top_k_mask=32,
        class_factored_head=True,
        qat=True,
    ),
}


def choose_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _git_commit() -> str:
    return (
        subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPOSITORY_ROOT)
        .decode("ascii")
        .strip()
    )


def train_and_evaluate_arm(
    arm_name: str,
    config: Stage3Config,
    iterations: int,
    batch_size: int,
    seed: int,
    device: str,
    processor: spm.SentencePieceProcessor,
    story_train: np.ndarray,
    story_valid: np.ndarray,
    chat_train: list,
    eval_general: list,
    eval_recall: list,
    eval_calc: list,
    checkpoint_path: Path,
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Stage3LanguageModel(config).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.05)

    started = time.time()
    seq_len = config.max_seq_len
    warmup = max(20, iterations // 10)
    peak_lr = 2.5e-3
    min_lr = 2.5e-4

    for step in range(iterations):
        if step == iterations // 2:
            model.freeze_all_power_of_two_shifts()
        if step < warmup:
            lr = peak_lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, iterations - warmup)
            lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # 50% story windows, 50% chat windows (bot-turn masked, zero loss on <calc> result tokens)
        if step % 2 == 0:
            inp, tgt, msk = sample_story_batch(story_train, batch_size, seq_len, rng, device)
        else:
            inp, tgt, msk = sample_chat_batch(chat_train, batch_size, seq_len, rng, device)

        logits = model(inp)
        loss = masked_cross_entropy_loss(logits, tgt, msk)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    model.freeze_all_power_of_two_shifts()
    elapsed = time.time() - started

    all_eval = eval_general + eval_recall + eval_calc
    bot_loss = evaluate_bot_token_loss(model, all_eval, seq_len=seq_len, device=device)
    story_val_loss = evaluate_story_validation_loss(
        model, story_valid, seq_len=seq_len, batch_size=batch_size, num_batches=12, device=device
    )
    free_metrics = evaluate_free_running_chat_metrics(
        model, eval_general, eval_recall, eval_calc, processor, device=device
    )

    attn_count = sum(1 for lt in config.layer_types if lt == "attn")
    est_ticks = estimate_stage3_architecture_ticks_32k_per_token(
        num_layers=config.num_layers,
        attention_layers=attn_count,
        width=config.width,
        kv_dim=config.kv_dim,
        expert_hidden=config.expert_hidden,
        active_top_k=config.top_k_mask,
        expert_count=config.expert_count,
        class_factored_head=config.class_factored_head,
    )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arm_name": arm_name,
            "config": config.to_dict(),
            "model_state_dict": model.state_dict(),
            "bot_token_loss": bot_loss,
            "story_validation_loss": story_val_loss,
            "free_metrics": free_metrics,
        },
        checkpoint_path,
    )

    return {
        "arm_name": arm_name,
        "parameters": param_count,
        "iterations": iterations,
        "batch_size": batch_size,
        "elapsed_seconds": round(elapsed, 2),
        "estimated_ticks_32k_per_token": round(est_ticks, 1),
        "bot_token_loss": round(bot_loss, 6),
        "story_validation_loss": round(story_val_loss, 6),
        **{k: round(v, 6) for k, v in free_metrics.items()},
    }


def select_e031_winner(summaries: list[dict]) -> dict:
    """Apply the runbook S3-T16 winner rule."""
    best_recall = max(s["name_recall_rate"] for s in summaries)
    eligible = [s for s in summaries if s["name_recall_rate"] >= best_recall - 0.10 + 1e-9]
    if not eligible:
        eligible = list(summaries)
    min_loss = min(s["bot_token_loss"] for s in eligible)
    within_two_pct = [s for s in eligible if s["bot_token_loss"] <= min_loss * 1.02]
    within_two_pct.sort(key=lambda s: (s["estimated_ticks_32k_per_token"], s["bot_token_loss"]))
    return within_two_pct[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261112)
    args = parser.parse_args()

    device = choose_device()
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    story_train = np.memmap(STORIES_TRAIN_BIN, dtype="<u2", mode="r")
    story_valid = np.memmap(STORIES_VALID_BIN, dtype="<u2", mode="r")
    chat_train = load_encoded_chat_jsonl(CHAT_TRAIN_JSONL, processor)
    eval_general = load_encoded_chat_jsonl(EVAL_DIR / "general_45tok.jsonl", processor)
    eval_recall = load_encoded_chat_jsonl(EVAL_DIR / "name_recall_45tok.jsonl", processor)
    eval_calc = load_encoded_chat_jsonl(EVAL_DIR / "calc_45tok.jsonl", processor)

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

    summaries: list[dict] = []
    for arm_name, cfg in ARMS.items():
        ckpt = BUILD_DIR / f"{arm_name}.pt"
        summary = train_and_evaluate_arm(
            arm_name=arm_name,
            config=cfg,
            iterations=args.iterations,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
            processor=processor,
            story_train=story_train,
            story_valid=story_valid,
            chat_train=chat_train,
            eval_general=eval_general,
            eval_recall=eval_recall,
            eval_calc=eval_calc,
            checkpoint_path=ckpt,
        )
        summaries.append(summary)
        print(f"[E031] {arm_name}: {json.dumps(summary)}")

    winner = select_e031_winner(summaries)
    commit = _git_commit()
    now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Write results.csv
    csv_lines = [
        "experiment_id,variant_name,metric_name,metric_unit,value,measurement_source,repetitions,median,min,max,iqr,git_commit,timestamp_utc"
    ]
    for s in summaries:
        arm = s["arm_name"]
        for metric, unit, src in (
            ("bot_token_loss", "nats", "host"),
            ("story_validation_loss", "nats", "host"),
            ("name_recall_rate", "fraction", "host"),
            ("end_of_reply_rate", "fraction", "host"),
            ("repetition_4gram_rate", "fraction", "host"),
            ("calc_syntax_valid_rate", "fraction", "host"),
            ("calc_answer_accuracy", "fraction", "host"),
            ("estimated_ticks_32k_per_token", "ticks_32k", "ESTIMATE"),
            ("elapsed_seconds", "seconds", "host"),
            ("parameters", "count", "host"),
        ):
            val = s[metric]
            csv_lines.append(
                f"E031,{arm},{metric},{unit},{val},{src},1,{val},{val},{val},0.0,{commit},{now_utc}"
            )
    (EXPERIMENT_DIR / "results.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    config_payload = {
        "experiment_id": "E031",
        "device": device,
        "seed": args.seed,
        "iterations": args.iterations,
        "batch_size": args.batch_size,
        "git_commit": commit,
        "timestamp_utc": now_utc,
        "winner_arm": winner["arm_name"],
        "arms": {name: cfg.to_dict() for name, cfg in ARMS.items()},
        "summaries": summaries,
    }
    (EXPERIMENT_DIR / "configuration.json").write_text(
        json.dumps(config_payload, indent=2) + "\n", encoding="utf-8"
    )
    (BUILD_DIR / "DONE").write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[E031] Winner: {winner['arm_name']}")


if __name__ == "__main__":
    main()

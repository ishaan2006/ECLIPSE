"""S3-T17 (E032): test Stage 3 add-ons and controls one at a time on the E031 `hybrid` winner.

Evaluates:
  1. `addon_copy_operator`: weight-free copy operator over prompt/context tokens
  2. `addon_per_layer_embeddings`: per-layer token embeddings (32-dim + projection)
  3. `addon_shared_anchor_64`: 64 always-on shared anchor units + 192 routed units per expert
  4. `addon_attn_layer_last`: attention layer at final index 5 instead of index 3
  5. `control_dense_head`: dense 256->1024 output head instead of 32x32 class-factored head
  6. `control_unmasked`: unmasked 256 hidden units instead of top-32 mask (and top-48 / top-64 if >5% better)

Keeps an add-on only if bot-token loss improves >= 1.0% or estimated ticks improve with <= 0.5% loss.
Writes the winning configuration to `train/configs/stage3_final.json` and copies its checkpoint to
`build/S3-T17/winner_checkpoint.pt`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import sentencepiece as spm

from train.run_e031_bakeoff import (
    CHAT_TRAIN_JSONL,
    EVAL_DIR,
    STORIES_TRAIN_BIN,
    STORIES_VALID_BIN,
    choose_device,
    train_and_evaluate_arm,
)
from train.stage3_dataset import DEFAULT_TOKENIZER_PATH, load_encoded_chat_jsonl
from train.stage3_model import Stage3Config

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = REPOSITORY_ROOT / "experiments/E032_architecture_addons"
BUILD_DIR = REPOSITORY_ROOT / "build/S3-T17"
FINAL_CONFIG_PATH = REPOSITORY_ROOT / "train/configs/stage3_final.json"
E031_CONFIG_JSON = REPOSITORY_ROOT / "experiments/E031_architecture_bakeoff/configuration.json"
E031_HYBRID_CKPT = REPOSITORY_ROOT / "build/S3-T16/hybrid.pt"


def _git_commit() -> str:
    return (
        subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPOSITORY_ROOT)
        .decode("ascii")
        .strip()
    )


def should_keep_addon(current_best: dict, candidate: dict) -> bool:
    """Keep an add-on if bot-token loss improves >= 1% OR ticks improve with <= 0.5% loss."""
    cur_loss = float(current_best["bot_token_loss"])
    cand_loss = float(candidate["bot_token_loss"])
    cur_ticks = float(current_best["estimated_ticks_32k_per_token"])
    cand_ticks = float(candidate["estimated_ticks_32k_per_token"])
    if cand_loss <= cur_loss * 0.99:
        return True
    return bool(cand_ticks < cur_ticks and cand_loss <= cur_loss * 1.005)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=250)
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

    current_config = Stage3Config(
        num_layers=6,
        layer_types=("mingru", "mingru", "mingru", "attn", "mingru", "mingru"),
        expert_count=4,
        top_k_mask=32,
        class_factored_head=True,
        qat=True,
    )

    # Load E031 hybrid baseline if already run with identical iterations/seed
    baseline_ckpt = BUILD_DIR / "baseline_hybrid.pt"
    if E031_CONFIG_JSON.is_file() and E031_HYBRID_CKPT.is_file():
        e031_data = json.loads(E031_CONFIG_JSON.read_text(encoding="utf-8"))
        hybrid_summaries = [s for s in e031_data["summaries"] if s["arm_name"] == "hybrid"]
        if hybrid_summaries and e031_data["iterations"] == args.iterations:
            current_summary = dict(hybrid_summaries[0])
            current_summary["arm_name"] = "baseline_hybrid"
            current_summary["kept"] = True
            shutil.copy2(E031_HYBRID_CKPT, baseline_ckpt)
        else:
            current_summary = train_and_evaluate_arm(
                "baseline_hybrid",
                current_config,
                args.iterations,
                args.batch_size,
                args.seed,
                device,
                processor,
                story_train,
                story_valid,
                chat_train,
                eval_general,
                eval_recall,
                eval_calc,
                baseline_ckpt,
            )
            current_summary["kept"] = True
    else:
        current_summary = train_and_evaluate_arm(
            "baseline_hybrid",
            current_config,
            args.iterations,
            args.batch_size,
            args.seed,
            device,
            processor,
            story_train,
            story_valid,
            chat_train,
            eval_general,
            eval_recall,
            eval_calc,
            baseline_ckpt,
        )
        current_summary["kept"] = True

    best_ckpt = baseline_ckpt
    summaries: list[dict] = [current_summary]
    configs_by_name: dict[str, dict] = {"baseline_hybrid": current_config.to_dict()}
    print(f"[E032] baseline_hybrid: {json.dumps(current_summary)}")

    addon_specs = [
        ("addon_copy_operator", lambda cfg: replace(cfg, use_copy_operator=True)),
        ("addon_per_layer_embeddings", lambda cfg: replace(cfg, per_layer_embeddings=True)),
        ("addon_shared_anchor_64", lambda cfg: replace(cfg, shared_anchor_units=64)),
        (
            "addon_attn_layer_last",
            lambda cfg: replace(cfg, layer_types=("mingru", "mingru", "mingru", "mingru", "mingru", "attn")),
        ),
    ]

    for addon_name, transform in addon_specs:
        cand_cfg = transform(current_config)
        ckpt_path = BUILD_DIR / f"{addon_name}.pt"
        summary_json_path = BUILD_DIR / f"{addon_name}.json"
        if ckpt_path.is_file() and summary_json_path.is_file():
            summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
        else:
            summary = train_and_evaluate_arm(
                addon_name,
                cand_cfg,
                args.iterations,
                args.batch_size,
                args.seed,
                device,
                processor,
                story_train,
                story_valid,
                chat_train,
                eval_general,
                eval_recall,
                eval_calc,
                ckpt_path,
            )
            summary_json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        kept = should_keep_addon(current_summary, summary)
        summary["kept"] = kept
        summaries.append(summary)
        configs_by_name[addon_name] = cand_cfg.to_dict()
        print(f"[E032] {addon_name} (kept={kept}): {json.dumps(summary)}")
        if kept:
            current_config = cand_cfg
            current_summary = summary
            best_ckpt = ckpt_path

    # Controls on the winning add-on config
    dense_cfg = replace(current_config, class_factored_head=False)
    dense_summary = train_and_evaluate_arm(
        "control_dense_head",
        dense_cfg,
        args.iterations,
        args.batch_size,
        args.seed,
        device,
        processor,
        story_train,
        story_valid,
        chat_train,
        eval_general,
        eval_recall,
        eval_calc,
        BUILD_DIR / "control_dense_head.pt",
    )
    dense_summary["kept"] = False
    summaries.append(dense_summary)
    configs_by_name["control_dense_head"] = dense_cfg.to_dict()
    print(f"[E032] control_dense_head: {json.dumps(dense_summary)}")

    unmasked_cfg = replace(current_config, top_k_mask=256)
    unmasked_summary = train_and_evaluate_arm(
        "control_unmasked",
        unmasked_cfg,
        args.iterations,
        args.batch_size,
        args.seed,
        device,
        processor,
        story_train,
        story_valid,
        chat_train,
        eval_general,
        eval_recall,
        eval_calc,
        BUILD_DIR / "control_unmasked.pt",
    )
    unmasked_summary["kept"] = False
    summaries.append(unmasked_summary)
    configs_by_name["control_unmasked"] = unmasked_cfg.to_dict()
    print(f"[E032] control_unmasked: {json.dumps(unmasked_summary)}")

    # Check if unmasked control is >5% better than current_summary
    if float(unmasked_summary["bot_token_loss"]) < float(current_summary["bot_token_loss"]) * 0.95:
        for k_val in (48, 64):
            k_name = f"fallback_top_{k_val}"
            k_cfg = replace(current_config, top_k_mask=k_val)
            k_ckpt = BUILD_DIR / f"{k_name}.pt"
            k_summary = train_and_evaluate_arm(
                k_name,
                k_cfg,
                args.iterations,
                args.batch_size,
                args.seed,
                device,
                processor,
                story_train,
                story_valid,
                chat_train,
                eval_general,
                eval_recall,
                eval_calc,
                k_ckpt,
            )
            kept_k = float(k_summary["bot_token_loss"]) <= float(unmasked_summary["bot_token_loss"]) * 1.05
            k_summary["kept"] = kept_k
            summaries.append(k_summary)
            configs_by_name[k_name] = k_cfg.to_dict()
            if kept_k:
                current_config = k_cfg
                current_summary = k_summary
                best_ckpt = k_ckpt
                break

    # Save final configuration and winner checkpoint
    FINAL_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_payload = {
        "architecture_name": "hybrid_recurrent_attention_moe",
        "description": "Stage 3 hybrid recurrent-attention model with mixture of experts (selected by E031 + E032)",
        "selected_variant": current_summary["arm_name"],
        "kernel_family": "mlt_int8",
        "config": current_config.to_dict(),
        "metrics_host": current_summary,
    }
    FINAL_CONFIG_PATH.write_text(json.dumps(final_payload, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(best_ckpt, BUILD_DIR / "winner_checkpoint.pt")

    commit = _git_commit()
    now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    csv_lines = [
        "experiment_id,variant_name,metric_name,metric_unit,value,measurement_source,repetitions,median,min,max,iqr,git_commit,timestamp_utc"
    ]
    for s in summaries:
        vname = s["arm_name"]
        for metric, unit, src in (
            ("bot_token_loss", "nats", "host"),
            ("story_validation_loss", "nats", "host"),
            ("name_recall_rate", "fraction", "host"),
            ("end_of_reply_rate", "fraction", "host"),
            ("repetition_4gram_rate", "fraction", "host"),
            ("estimated_ticks_32k_per_token", "ticks_32k", "ESTIMATE"),
            ("parameters", "count", "host"),
        ):
            val = s[metric]
            csv_lines.append(
                f"E032,{vname},{metric},{unit},{val},{src},1,{val},{val},{val},0.0,{commit},{now_utc}"
            )
    (EXPERIMENT_DIR / "results.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    exp_config = {
        "experiment_id": "E032",
        "device": device,
        "seed": args.seed,
        "iterations": args.iterations,
        "batch_size": args.batch_size,
        "git_commit": commit,
        "timestamp_utc": now_utc,
        "winner_variant": current_summary["arm_name"],
        "final_config": current_config.to_dict(),
        "variants": configs_by_name,
        "summaries": summaries,
    }
    (EXPERIMENT_DIR / "configuration.json").write_text(json.dumps(exp_config, indent=2) + "\n", encoding="utf-8")
    (BUILD_DIR / "DONE").write_text(json.dumps(exp_config, indent=2) + "\n", encoding="utf-8")
    print(f"[E032] Final selected variant: {current_summary['arm_name']} -> {FINAL_CONFIG_PATH}")


if __name__ == "__main__":
    main()

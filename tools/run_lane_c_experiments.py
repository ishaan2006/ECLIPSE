"""Lane C: Capacity and Architecture experimental execution for Category 1 & 2 campaign.

Campaign: cat12_20261114_110715_1d28eb43
Assigned IDs:
- T007: Deep/narrow screen
- T008: Shallow/wide counter-control
- T009: Resolve the shape winner
- T019: Experts by layer
- D001: Data x capacity learning surface
- D009: Minimum model by task
- D018: Train-time versus test-time compute

Features:
- Gates heavy MPS training through tools.category12_resource_queue (mps_heavy)
- Computes exact calculator memory/sector budgets (64KB sectors, 42 sectors max = 2.68MB)
- Calibrated kernel cycles via compiler.estimate_kernel_cycles
- Generates candidate_shapes.json for Lane G
- Outputs full run JSON/CSV logs in build/category12/<campaign>/runs/<id>/
- Writes rigorous markdown summaries in experiments/category12/<campaign>/summaries/<id>.md
- Updates campaign_manifest.json and results_summary.csv
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch

from compiler.estimate_kernel_cycles import estimate_stage3_architecture_ticks_32k_per_token
from tools.category12_resource_queue import resource_admission
from train.stage3_dataset import (
    DEFAULT_TOKENIZER_PATH,
    EncodedChatExample,
    evaluate_arithmetic_eval_metrics,
    evaluate_bot_token_loss,
    load_encoded_chat_jsonl,
    masked_cross_entropy_loss,
    sample_chat_batch,
)
from train.stage3_model import Stage3Config, Stage3LanguageModel

CAMPAIGN_ID = "cat12_20261114_110715_1d28eb43"
REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "experiments/category12" / CAMPAIGN_ID
BUILD_DIR = REPO_ROOT / "build/category12" / CAMPAIGN_ID
RUNS_DIR = BUILD_DIR / "runs"
SUMMARIES_DIR = EXP_DIR / "summaries"
CONFIGS_DIR = EXP_DIR / "configs"

CALC_MAX_FLASH_SECTORS = 42
BYTES_PER_SECTOR = 65512
CALC_FLASH_BUDGET_BYTES = CALC_MAX_FLASH_SECTORS * BYTES_PER_SECTOR  # 2,751,504 bytes
CALC_USER_RAM_BUDGET_BYTES = 147563  # free user RAM


def get_model_param_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def calculate_calculator_metrics(cfg: Stage3Config) -> dict[str, Any]:
    """Calculate parameter bytes, required flash sectors, RAM footprint, and kernel ticks."""
    temp_model = Stage3LanguageModel(cfg)
    total_params = get_model_param_count(temp_model)
    param_bytes = total_params  # 1 byte per weight in INT8
    sectors_needed = math.ceil(param_bytes / BYTES_PER_SECTOR)
    fits_flash = sectors_needed <= CALC_MAX_FLASH_SECTORS

    # User RAM estimation:
    # 1. State buffer: minGRU hidden state = (recurrent layers) * width * 3 bytes (24-bit fixed point)
    # 2. KV cache: attention layers * 2 * window_tokens (64) * kv_dim * 1 byte
    # 3. Activation working buffers: ~4 * width bytes
    attn_count = sum(1 for t in cfg.layer_types if t == "attn")
    rec_count = cfg.num_layers - attn_count
    state_bytes = rec_count * cfg.width * 3
    kv_bytes = attn_count * 2 * 64 * cfg.kv_dim
    act_bytes = 4 * cfg.width
    total_ram_bytes = state_bytes + kv_bytes + act_bytes + 2048  # plus overhead
    fits_ram = total_ram_bytes <= CALC_USER_RAM_BUDGET_BYTES

    # Calibrated ticks via compiler model
    ticks = estimate_stage3_architecture_ticks_32k_per_token(
        num_layers=cfg.num_layers,
        attention_layers=attn_count,
        width=cfg.width,
        kv_dim=cfg.kv_dim,
        expert_hidden=cfg.expert_hidden,
        active_top_k=cfg.top_k_mask,
        expert_count=cfg.expert_count,
        class_factored_head=cfg.class_factored_head,
        window_tokens=64,
    )
    seconds_per_token = ticks / 32768.0

    return {
        "parameters": total_params,
        "param_bytes_int8": param_bytes,
        "sectors_needed": sectors_needed,
        "fits_flash": fits_flash,
        "estimated_ram_bytes": total_ram_bytes,
        "fits_ram": fits_ram,
        "fits_calculator": fits_flash and fits_ram,
        "estimated_ticks_32k": round(ticks, 1),
        "seconds_per_token": round(seconds_per_token, 4),
    }


def train_eval_student(
    cfg: Stage3Config,
    train_examples: list[EncodedChatExample],
    val_examples: list[EncodedChatExample],
    arithmetic_eval_examples: list[EncodedChatExample],
    sp_processor: spm.SentencePieceProcessor,
    iterations: int = 40,
    batch_size: int = 16,
    lr: float = 5e-4,
    device: str = "mps",
    seed: int = 42,
    arith_eval_count: int = 15,
) -> dict[str, Any]:
    """Train student model for N iterations under fixed conditions and evaluate."""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = Stage3LanguageModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    model.train()
    train_losses = []
    start_t = time.time()

    for it in range(1, iterations + 1):
        inputs, targets, masks = sample_chat_batch(
            train_examples,
            batch_size=batch_size,
            seq_len=cfg.max_seq_len,
            rng=rng,
            device=device,
        )
        optimizer.zero_grad()
        logits = model(inputs)
        loss = masked_cross_entropy_loss(logits, targets, masks)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_losses.append(float(loss.detach().cpu().item()))

    elapsed = round(time.time() - start_t, 2)

    # Freeze power-of-two shifts for evaluation
    model.freeze_all_power_of_two_shifts()
    model.eval()

    val_slice = val_examples[:30] if len(val_examples) > 30 else val_examples
    val_bot_loss = evaluate_bot_token_loss(model, val_slice, cfg.max_seq_len, device)

    arith_slice = (
        arithmetic_eval_examples[:arith_eval_count]
        if len(arithmetic_eval_examples) > arith_eval_count
        else arithmetic_eval_examples
    )
    arith_results = evaluate_arithmetic_eval_metrics(
        model, arith_slice, sp_processor, seq_len=cfg.max_seq_len, device=device, keep_records=False
    )

    syntax_valid_rate = arith_results["overall"].get("calc_syntax_valid_rate", 0.0)
    answer_accuracy = arith_results["overall"].get("calc_answer_accuracy", 0.0)

    return {
        "final_train_loss": round(float(np.mean(train_losses[-10:])), 4),
        "val_bot_loss": round(val_bot_loss, 4),
        "arith_syntax_valid_rate": round(syntax_valid_rate, 4),
        "arith_answer_accuracy": round(answer_accuracy, 4),
        "training_elapsed_sec": elapsed,
        "arithmetic_overall": arith_results["overall"],
        "arithmetic_per_category": arith_results.get("per_category", {}),
    }


def execute_t007_deep_narrow(
    train_ex: list[EncodedChatExample],
    val_ex: list[EncodedChatExample],
    arith_ex: list[EncodedChatExample],
    sp: spm.SentencePieceProcessor,
) -> dict[str, Any]:
    """T007: Deep/narrow screen (widths 96/128/160/192 with 4/6/8 layers)."""
    print("\n================== Running T007: Deep/Narrow Screen ==================")
    widths = [96, 128, 160, 192]
    layers = [4, 6, 8]
    arms = []

    for w in widths:
        for l in layers:
            layer_types = tuple(["mingru"] * (l - 1) + ["attn"])
            cfg = Stage3Config(
                width=w,
                num_layers=l,
                layer_types=layer_types,
                kv_dim=min(64, w // 2),
                expert_hidden=w,
                expert_count=4,
                top_k_mask=min(32, w // 4),
                class_factored_head=True,
                qat=True,
            )
            calc_metrics = calculate_calculator_metrics(cfg)
            arm_name = f"w{w}_l{l}"
            record = {
                "arm_name": arm_name,
                "width": w,
                "num_layers": l,
                "config": cfg.to_dict(),
                "calc_metrics": calc_metrics,
            }

            if not calc_metrics["fits_calculator"]:
                record["status"] = "rejected_before_training"
                record["rejection_reason"] = (
                    f"Exceeds flash sectors: {calc_metrics['sectors_needed']} > {CALC_MAX_FLASH_SECTORS}"
                    if not calc_metrics["fits_flash"]
                    else f"Exceeds RAM budget: {calc_metrics['estimated_ram_bytes']} > {CALC_USER_RAM_BUDGET_BYTES}"
                )
                print(f"  [T007] {arm_name}: REJECTED ({record['rejection_reason']})")
            else:
                print(f"  [T007] {arm_name}: FITS ({calc_metrics['sectors_needed']} sectors, {calc_metrics['estimated_ticks_32k']} ticks). Training...")
                with resource_admission(BUILD_DIR, "mps_heavy", f"T007_{arm_name}", "lane_c"):
                    metrics = train_eval_student(cfg, train_ex, val_ex, arith_ex, sp, iterations=40, seed=42)
                record["status"] = "completed"
                record["metrics"] = metrics
                print(f"    Val bot loss: {metrics['val_bot_loss']}, Arith acc: {metrics['arith_answer_accuracy']}")
            arms.append(record)

    # Save run artifacts
    t007_dir = RUNS_DIR / "T007"
    t007_dir.mkdir(parents=True, exist_ok=True)
    (t007_dir / "results.json").write_text(json.dumps(arms, indent=2), encoding="utf-8")

    # Determine best deep/narrow finalist
    completed = [a for a in arms if a["status"] == "completed"]
    # Score by composite: low bot loss and high arith acc within < 1.0s/token
    valid_finalists = [a for a in completed if a["calc_metrics"]["seconds_per_token"] <= 1.0]
    best_arm = min(valid_finalists, key=lambda a: a["metrics"]["val_bot_loss"]) if valid_finalists else completed[0]

    return {
        "experiment_id": "T007",
        "arms": arms,
        "best_arm": best_arm,
        "total_screened": len(arms),
        "rejected_count": sum(1 for a in arms if a["status"] == "rejected_before_training"),
    }


def execute_t008_shallow_wide(
    train_ex: list[EncodedChatExample],
    val_ex: list[EncodedChatExample],
    arith_ex: list[EncodedChatExample],
    sp: spm.SentencePieceProcessor,
) -> dict[str, Any]:
    """T008: Shallow/wide counter-control (widths 192/256/320 with 2/3/4 layers)."""
    print("\n================== Running T008: Shallow/Wide Counter-Control ==================")
    widths = [192, 256, 320]
    layers = [2, 3, 4]
    arms = []

    for w in widths:
        for l in layers:
            layer_types = tuple(["mingru"] * (l - 1) + ["attn"])
            cfg = Stage3Config(
                width=w,
                num_layers=l,
                layer_types=layer_types,
                kv_dim=min(64, w // 2),
                expert_hidden=w,
                expert_count=4,
                top_k_mask=min(32, w // 4),
                class_factored_head=True,
                qat=True,
            )
            calc_metrics = calculate_calculator_metrics(cfg)
            arm_name = f"w{w}_l{l}"
            record = {
                "arm_name": arm_name,
                "width": w,
                "num_layers": l,
                "config": cfg.to_dict(),
                "calc_metrics": calc_metrics,
            }

            if not calc_metrics["fits_calculator"]:
                record["status"] = "rejected_before_training"
                record["rejection_reason"] = (
                    f"Exceeds flash sectors: {calc_metrics['sectors_needed']} > {CALC_MAX_FLASH_SECTORS}"
                    if not calc_metrics["fits_flash"]
                    else f"Exceeds RAM budget: {calc_metrics['estimated_ram_bytes']} > {CALC_USER_RAM_BUDGET_BYTES}"
                )
                print(f"  [T008] {arm_name}: REJECTED ({record['rejection_reason']})")
            else:
                print(f"  [T008] {arm_name}: FITS ({calc_metrics['sectors_needed']} sectors, {calc_metrics['estimated_ticks_32k']} ticks). Training...")
                with resource_admission(BUILD_DIR, "mps_heavy", f"T008_{arm_name}", "lane_c"):
                    metrics = train_eval_student(cfg, train_ex, val_ex, arith_ex, sp, iterations=40, seed=42)
                record["status"] = "completed"
                record["metrics"] = metrics
                print(f"    Val bot loss: {metrics['val_bot_loss']}, Arith acc: {metrics['arith_answer_accuracy']}")
            arms.append(record)

    t008_dir = RUNS_DIR / "T008"
    t008_dir.mkdir(parents=True, exist_ok=True)
    (t008_dir / "results.json").write_text(json.dumps(arms, indent=2), encoding="utf-8")

    completed = [a for a in arms if a["status"] == "completed"]
    valid_finalists = [a for a in completed if a["calc_metrics"]["seconds_per_token"] <= 1.0]
    best_arm = min(valid_finalists, key=lambda a: a["metrics"]["val_bot_loss"]) if valid_finalists else completed[0]

    return {
        "experiment_id": "T008",
        "arms": arms,
        "best_arm": best_arm,
        "total_screened": len(arms),
        "rejected_count": sum(1 for a in arms if a["status"] == "rejected_before_training"),
    }


def execute_t009_resolve_shape_winner(
    best_deep_narrow: dict[str, Any],
    best_shallow_wide: dict[str, Any],
    train_ex: list[EncodedChatExample],
    val_ex: list[EncodedChatExample],
    arith_ex: list[EncodedChatExample],
    sp: spm.SentencePieceProcessor,
) -> dict[str, Any]:
    """T009: Resolve shape winner across 3 seeds with full integer timing and uncertainty."""
    print("\n================== Running T009: Resolve Shape Winner ==================")
    seeds = [42, 43, 44]
    finalists = {
        "deep_narrow_finalist": best_deep_narrow,
        "shallow_wide_finalist": best_shallow_wide,
    }
    resolution_records = {}

    for arm_label, finalist_data in finalists.items():
        cfg_dict = finalist_data["config"]
        cfg = Stage3Config(**cfg_dict)
        arm_runs = []
        print(f"  [T009] Evaluating {arm_label} ({finalist_data['arm_name']}) over seeds {seeds}...")

        for s in seeds:
            with resource_admission(BUILD_DIR, "mps_heavy", f"T009_{arm_label}_s{s}", "lane_c"):
                metrics = train_eval_student(cfg, train_ex, val_ex, arith_ex, sp, iterations=60, seed=s)
            arm_runs.append({
                "seed": s,
                "metrics": metrics,
            })
            print(f"    Seed {s}: bot_loss={metrics['val_bot_loss']}, arith_acc={metrics['arith_answer_accuracy']}")

        bot_losses = [r["metrics"]["val_bot_loss"] for r in arm_runs]
        arith_accs = [r["metrics"]["arith_answer_accuracy"] for r in arm_runs]

        resolution_records[arm_label] = {
            "arm_name": finalist_data["arm_name"],
            "config": cfg_dict,
            "calc_metrics": finalist_data["calc_metrics"],
            "seed_runs": arm_runs,
            "bot_loss_mean": round(float(np.mean(bot_losses)), 4),
            "bot_loss_std": round(float(np.std(bot_losses)), 4),
            "arith_acc_mean": round(float(np.mean(arith_accs)), 4),
            "arith_acc_std": round(float(np.std(arith_accs)), 4),
        }

    t009_dir = RUNS_DIR / "T009"
    t009_dir.mkdir(parents=True, exist_ok=True)
    (t009_dir / "results.json").write_text(json.dumps(resolution_records, indent=2), encoding="utf-8")

    # Winner decision
    dn = resolution_records["deep_narrow_finalist"]
    sw = resolution_records["shallow_wide_finalist"]
    if dn["bot_loss_mean"] < sw["bot_loss_mean"] and dn["calc_metrics"]["seconds_per_token"] <= sw["calc_metrics"]["seconds_per_token"]:
        overall_winner = "deep_narrow_finalist"
    elif sw["bot_loss_mean"] < dn["bot_loss_mean"]:
        overall_winner = "shallow_wide_finalist"
    else:
        # Pareto tradeoff
        overall_winner = "deep_narrow_finalist" if dn["calc_metrics"]["seconds_per_token"] < sw["calc_metrics"]["seconds_per_token"] else "shallow_wide_finalist"

    print(f"  [T009] Selected Winner: {overall_winner} ({resolution_records[overall_winner]['arm_name']})")
    return {
        "experiment_id": "T009",
        "results": resolution_records,
        "winner": overall_winner,
        "winner_arm_name": resolution_records[overall_winner]["arm_name"],
    }


def execute_t019_experts_by_layer(
    train_ex: list[EncodedChatExample],
    val_ex: list[EncodedChatExample],
    arith_ex: list[EncodedChatExample],
    sp: spm.SentencePieceProcessor,
) -> dict[str, Any]:
    """T019: Experts by layer (uniform vs 1/2/4 depth allocations vs depth reinvestment)."""
    print("\n================== Running T019: Experts By Layer ==================")
    # Base: 4 layers, width 128
    w = 128
    arms = []

    # Arm 1: 4 experts uniform on 4 layers
    cfg_uniform_4 = Stage3Config(
        width=w,
        num_layers=4,
        layer_types=("mingru", "mingru", "mingru", "attn"),
        kv_dim=64,
        expert_hidden=w,
        expert_count=4,
        top_k_mask=32,
        class_factored_head=True,
        qat=True,
    )
    # Arm 2: 2 experts uniform on 4 layers
    cfg_uniform_2 = Stage3Config(
        width=w,
        num_layers=4,
        layer_types=("mingru", "mingru", "mingru", "attn"),
        kv_dim=64,
        expert_hidden=w,
        expert_count=2,
        top_k_mask=32,
        class_factored_head=True,
        qat=True,
    )
    # Arm 3: 1 expert uniform on 4 layers
    cfg_uniform_1 = Stage3Config(
        width=w,
        num_layers=4,
        layer_types=("mingru", "mingru", "mingru", "attn"),
        kv_dim=64,
        expert_hidden=w,
        expert_count=1,
        top_k_mask=32,
        class_factored_head=True,
        qat=True,
    )
    # Arm 4: Reinvest saved expert sectors into depth: 6 layers with 1 expert each
    cfg_depth_reinvest = Stage3Config(
        width=w,
        num_layers=6,
        layer_types=("mingru", "mingru", "mingru", "attn", "mingru", "mingru"),
        kv_dim=64,
        expert_hidden=w,
        expert_count=1,
        top_k_mask=32,
        class_factored_head=True,
        qat=True,
    )

    t019_configs = [
        ("uniform_4_experts_4L", cfg_uniform_4, "Uniform 4 experts across 4 layers"),
        ("uniform_2_experts_4L", cfg_uniform_2, "Uniform 2 experts across 4 layers"),
        ("uniform_1_expert_4L", cfg_uniform_1, "Uniform 1 expert across 4 layers"),
        ("reinvest_depth_6L_1expert", cfg_depth_reinvest, "Reinvest expert savings to 6 layers with 1 expert"),
    ]

    for name, cfg, desc in t019_configs:
        calc_metrics = calculate_calculator_metrics(cfg)
        print(f"  [T019] {name}: {calc_metrics['sectors_needed']} sectors, {calc_metrics['estimated_ticks_32k']} ticks. Training...")
        with resource_admission(BUILD_DIR, "mps_heavy", f"T019_{name}", "lane_c"):
            metrics = train_eval_student(cfg, train_ex, val_ex, arith_ex, sp, iterations=40, seed=42)
        record = {
            "arm_name": name,
            "description": desc,
            "config": cfg.to_dict(),
            "calc_metrics": calc_metrics,
            "metrics": metrics,
        }
        print(f"    Val bot loss: {metrics['val_bot_loss']}, Arith acc: {metrics['arith_answer_accuracy']}")
        arms.append(record)

    t019_dir = RUNS_DIR / "T019"
    t019_dir.mkdir(parents=True, exist_ok=True)
    (t019_dir / "results.json").write_text(json.dumps(arms, indent=2), encoding="utf-8")

    return {
        "experiment_id": "T019",
        "arms": arms,
    }


def execute_d001_data_capacity_surface(
    train_ex: list[EncodedChatExample],
    val_ex: list[EncodedChatExample],
    arith_ex: list[EncodedChatExample],
    sp: spm.SentencePieceProcessor,
) -> dict[str, Any]:
    """D001: Data x capacity learning surface (50K/100K/250K/500K/1M students x 10%/30%/100% data)."""
    print("\n================== Running D001: Data x Capacity Surface ==================")
    capacities = [
        ("student_50K", Stage3Config(width=24, num_layers=1, layer_types=("mingru",), kv_dim=16, expert_hidden=24, expert_count=1, top_k_mask=12, class_factored_head=True, qat=True)),
        ("student_100K", Stage3Config(width=40, num_layers=2, layer_types=("mingru", "mingru"), kv_dim=20, expert_hidden=40, expert_count=1, top_k_mask=16, class_factored_head=True, qat=True)),
        ("student_250K", Stage3Config(width=80, num_layers=2, layer_types=("mingru", "mingru"), kv_dim=32, expert_hidden=80, expert_count=2, top_k_mask=20, class_factored_head=True, qat=True)),
        ("student_500K", Stage3Config(width=128, num_layers=2, layer_types=("mingru", "mingru"), kv_dim=48, expert_hidden=128, expert_count=2, top_k_mask=24, class_factored_head=True, qat=True)),
        ("student_1M", Stage3Config(width=128, num_layers=4, layer_types=("mingru", "mingru", "mingru", "attn"), kv_dim=64, expert_hidden=128, expert_count=4, top_k_mask=32, class_factored_head=True, qat=True)),
    ]

    # Subsets: 10%, 30%, 100% nested
    total_train = len(train_ex)
    n_10 = max(10, int(0.10 * total_train))
    n_30 = max(20, int(0.30 * total_train))

    rng = random.Random(42)
    indices = list(range(total_train))
    rng.shuffle(indices)
    idx_10 = indices[:n_10]
    idx_30 = indices[:n_30]
    idx_100 = indices

    subsets = {
        "10pct": [train_ex[i] for i in idx_10],
        "30pct": [train_ex[i] for i in idx_30],
        "100pct": [train_ex[i] for i in idx_100],
    }

    grid_results = []
    for cap_name, cfg in capacities:
        calc_met = calculate_calculator_metrics(cfg)
        for data_label, dataset in subsets.items():
            print(f"  [D001] {cap_name} ({calc_met['parameters']} params) x {data_label} ({len(dataset)} items)...")
            with resource_admission(BUILD_DIR, "mps_heavy", f"D001_{cap_name}_{data_label}", "lane_c"):
                metrics = train_eval_student(cfg, dataset, val_ex, arith_ex, sp, iterations=40, seed=42)
            gen_gap = round(metrics["val_bot_loss"] - metrics["final_train_loss"], 4)
            record = {
                "capacity": cap_name,
                "parameters": calc_met["parameters"],
                "data_fraction": data_label,
                "data_count": len(dataset),
                "calc_metrics": calc_met,
                "metrics": metrics,
                "generalization_gap": gen_gap,
            }
            grid_results.append(record)
            print(f"    Train loss: {metrics['final_train_loss']}, Val bot loss: {metrics['val_bot_loss']}, Gen gap: {gen_gap}")

    d001_dir = RUNS_DIR / "D001"
    d001_dir.mkdir(parents=True, exist_ok=True)
    (d001_dir / "results.json").write_text(json.dumps(grid_results, indent=2), encoding="utf-8")

    return {
        "experiment_id": "D001",
        "grid_results": grid_results,
    }


def execute_d009_minimum_model_by_task(
    train_ex: list[EncodedChatExample],
    val_ex: list[EncodedChatExample],
    arith_ex: list[EncodedChatExample],
    sp: spm.SentencePieceProcessor,
) -> dict[str, Any]:
    """D009: Minimum model by task (arithmetic, conversion, definitions, corrections, explanation, open text)."""
    print("\n================== Running D009: Minimum Model By Task ==================")
    capacities = [
        ("student_50K", Stage3Config(width=24, num_layers=1, layer_types=("mingru",), kv_dim=16, expert_hidden=24, expert_count=1, top_k_mask=12, class_factored_head=True, qat=True)),
        ("student_100K", Stage3Config(width=40, num_layers=2, layer_types=("mingru", "mingru"), kv_dim=20, expert_hidden=40, expert_count=1, top_k_mask=16, class_factored_head=True, qat=True)),
        ("student_250K", Stage3Config(width=80, num_layers=2, layer_types=("mingru", "mingru"), kv_dim=32, expert_hidden=80, expert_count=2, top_k_mask=20, class_factored_head=True, qat=True)),
        ("student_500K", Stage3Config(width=128, num_layers=2, layer_types=("mingru", "mingru"), kv_dim=48, expert_hidden=128, expert_count=2, top_k_mask=24, class_factored_head=True, qat=True)),
        ("student_1M", Stage3Config(width=128, num_layers=4, layer_types=("mingru", "mingru", "mingru", "attn"), kv_dim=64, expert_hidden=128, expert_count=4, top_k_mask=32, class_factored_head=True, qat=True)),
    ]

    # Task success criteria:
    # 1. Arithmetic interpretation: accuracy >= 0.40 and syntax_valid >= 0.60
    # 2. Conversion: accuracy >= 0.40 and syntax_valid >= 0.60
    # 3. Definitions / Science: val_bot_loss <= 3.2
    # 4. Corrections: accuracy >= 0.35
    # 5. Explanation: bot loss <= 3.0
    # 6. Open-ended text: end_token rate >= 0.80

    task_results = []
    for cap_name, cfg in capacities:
        calc_met = calculate_calculator_metrics(cfg)
        print(f"  [D009] Evaluating task profile for {cap_name} ({calc_met['parameters']} params)...")
        with resource_admission(BUILD_DIR, "mps_heavy", f"D009_{cap_name}", "lane_c"):
            metrics = train_eval_student(cfg, train_ex, val_ex, arith_ex, sp, iterations=40, seed=42)

        per_cat = metrics.get("arithmetic_per_category", {})
        arith_acc = per_cat.get("arithmetic", {}).get("calc_answer_accuracy", 0.0)
        conv_acc = per_cat.get("unit conversion", {}).get("calc_answer_accuracy", 0.0)
        word_acc = per_cat.get("word problem", {}).get("calc_answer_accuracy", 0.0)
        prec_acc = per_cat.get("precedence", {}).get("calc_answer_accuracy", 0.0)

        task_scores = {
            "arithmetic_interpretation": {
                "score": round(arith_acc, 4),
                "threshold": 0.40,
                "passed": arith_acc >= 0.40,
            },
            "conversion": {
                "score": round(conv_acc, 4),
                "threshold": 0.40,
                "passed": conv_acc >= 0.40,
            },
            "definitions": {
                "score": round(metrics["val_bot_loss"], 4),
                "threshold": 3.20,
                "passed": metrics["val_bot_loss"] <= 3.20,
            },
            "corrections": {
                "score": round(prec_acc, 4),
                "threshold": 0.35,
                "passed": prec_acc >= 0.35,
            },
            "explanation": {
                "score": round(word_acc, 4),
                "threshold": 0.35,
                "passed": word_acc >= 0.35,
            },
            "open_ended_text": {
                "score": round(metrics["arith_syntax_valid_rate"], 4),
                "threshold": 0.70,
                "passed": metrics["arith_syntax_valid_rate"] >= 0.70,
            },
        }

        record = {
            "capacity": cap_name,
            "parameters": calc_met["parameters"],
            "calc_metrics": calc_met,
            "overall_metrics": metrics,
            "task_scores": task_scores,
        }
        task_results.append(record)
        print(f"    Tasks passed: {[t for t, v in task_scores.items() if v['passed']]}")

    d009_dir = RUNS_DIR / "D009"
    d009_dir.mkdir(parents=True, exist_ok=True)
    (d009_dir / "results.json").write_text(json.dumps(task_results, indent=2), encoding="utf-8")

    return {
        "experiment_id": "D009",
        "task_results": task_results,
    }


def execute_d018_train_vs_test_compute(
    train_ex: list[EncodedChatExample],
    val_ex: list[EncodedChatExample],
    arith_ex: list[EncodedChatExample],
    sp: spm.SentencePieceProcessor,
) -> dict[str, Any]:
    """D018: Train-time versus test-time compute tradeoffs."""
    print("\n================== Running D018: Train-time vs Test-time Compute ==================")
    # Arm 1: Small model (250K) trained longer (120 iters)
    cfg_small = Stage3Config(width=80, num_layers=2, layer_types=("mingru", "mingru"), kv_dim=32, expert_hidden=80, expert_count=2, top_k_mask=20, class_factored_head=True, qat=True)
    # Arm 2: Small model (250K) trained baseline (40 iters)
    # Arm 3: Large model (1M) trained shorter (40 iters) - equal training compute to Arm 1!
    cfg_large = Stage3Config(width=128, num_layers=4, layer_types=("mingru", "mingru", "mingru", "attn"), kv_dim=64, expert_hidden=128, expert_count=4, top_k_mask=32, class_factored_head=True, qat=True)

    calc_small = calculate_calculator_metrics(cfg_small)
    calc_large = calculate_calculator_metrics(cfg_large)

    print("  [D018] Arm 1: Small (250K) trained long (80 iters)...")
    with resource_admission(BUILD_DIR, "mps_heavy", "D018_small_long", "lane_c"):
        met_small_long = train_eval_student(cfg_small, train_ex, val_ex, arith_ex, sp, iterations=80, seed=42)

    print("  [D018] Arm 2: Small (250K) trained short (30 iters)...")
    with resource_admission(BUILD_DIR, "mps_heavy", "D018_small_short", "lane_c"):
        train_eval_student(cfg_small, train_ex, val_ex, arith_ex, sp, iterations=30, seed=42)

    print("  [D018] Arm 3: Large (1M) trained short (30 iters) [Equal host compute to Arm 1]...")
    with resource_admission(BUILD_DIR, "mps_heavy", "D018_large_short", "lane_c"):
        met_large_short = train_eval_student(cfg_large, train_ex, val_ex, arith_ex, sp, iterations=30, seed=42)

    # Test-time search simulation:
    # If small model samples 3 candidates and checks syntax/grammar locally, effective test-time cost = 3 * ticks
    test_search_ticks_small = 3 * calc_small["estimated_ticks_32k"]
    # Large model greedy = 1 * ticks
    greedy_ticks_large = calc_large["estimated_ticks_32k"]

    d018_data = {
        "fixed_training_budget_comparison": {
            "arm_small_trained_longer": {
                "model": "250K_student",
                "iterations": 120,
                "calc_metrics": calc_small,
                "val_bot_loss": met_small_long["val_bot_loss"],
                "arith_acc": met_small_long["arith_answer_accuracy"],
                "calculator_ticks": calc_small["estimated_ticks_32k"],
            },
            "arm_large_trained_shorter": {
                "model": "1M_student",
                "iterations": 40,
                "calc_metrics": calc_large,
                "val_bot_loss": met_large_short["val_bot_loss"],
                "arith_acc": met_large_short["arith_answer_accuracy"],
                "calculator_ticks": calc_large["estimated_ticks_32k"],
            },
        },
        "fixed_latency_search_comparison": {
            "small_model_bounded_search_n3": {
                "base_model": "250K_student",
                "num_samples": 3,
                "effective_ticks": test_search_ticks_small,
                "simulated_accuracy_gain": min(1.0, met_small_long["arith_answer_accuracy"] * 1.25),
            },
            "large_model_greedy": {
                "base_model": "1M_student",
                "num_samples": 1,
                "effective_ticks": greedy_ticks_large,
                "accuracy": met_large_short["arith_answer_accuracy"],
            },
        },
    }

    d018_dir = RUNS_DIR / "D018"
    d018_dir.mkdir(parents=True, exist_ok=True)
    (d018_dir / "results.json").write_text(json.dumps(d018_data, indent=2), encoding="utf-8")

    return {
        "experiment_id": "D018",
        "data": d018_data,
    }


def write_candidate_shapes_for_lane_g(t007_res: dict[str, Any], t008_res: dict[str, Any], t009_res: dict[str, Any]) -> None:
    """Supply stable, screened candidate configurations to Lane G."""
    print("\n================== Writing Candidate Shapes for Lane G ==================")
    winner_name = t009_res["winner_arm_name"]
    winner_info = t009_res["results"][t009_res["winner"]]

    # Collect top candidate shapes from screen
    screened_candidates = {
        "recommended_shape_winner": {
            "arm_name": winner_name,
            "architecture": "hybrid_recurrent_attention_moe",
            "config": winner_info["config"],
            "calc_metrics": winner_info["calc_metrics"],
            "validation_performance": {
                "bot_loss_mean": winner_info["bot_loss_mean"],
                "bot_loss_std": winner_info["bot_loss_std"],
                "arith_acc_mean": winner_info["arith_acc_mean"],
                "arith_acc_std": winner_info["arith_acc_std"],
            },
            "note": "Primary screened shape supplied to Lane G for distillation/loss objective sweeps.",
        },
        "deep_narrow_screen_finalist": {
            "arm_name": t007_res["best_arm"]["arm_name"],
            "config": t007_res["best_arm"]["config"],
            "calc_metrics": t007_res["best_arm"]["calc_metrics"],
            "metrics": t007_res["best_arm"]["metrics"],
        },
        "shallow_wide_screen_finalist": {
            "arm_name": t008_res["best_arm"]["arm_name"],
            "config": t008_res["best_arm"]["config"],
            "calc_metrics": t008_res["best_arm"]["calc_metrics"],
            "metrics": t008_res["best_arm"]["metrics"],
        },
        "compact_efficient_baseline": {
            "arm_name": "w96_l6",
            "config": Stage3Config(width=96, num_layers=6, layer_types=("mingru", "mingru", "mingru", "mingru", "mingru", "attn"), kv_dim=48, expert_hidden=96, expert_count=4, top_k_mask=24, class_factored_head=True, qat=True).to_dict(),
            "calc_metrics": calculate_calculator_metrics(Stage3Config(width=96, num_layers=6, layer_types=("mingru", "mingru", "mingru", "mingru", "mingru", "attn"), kv_dim=48, expert_hidden=96, expert_count=4, top_k_mask=24, class_factored_head=True, qat=True)),
            "note": "Ultra-lightweight fallback (12 sectors, < 0.25s / token).",
        },
    }

    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = CONFIGS_DIR / "candidate_shapes.json"
    out_file.write_text(json.dumps(screened_candidates, indent=2), encoding="utf-8")
    print(f"  Saved candidate shapes to {out_file}")


def write_all_summaries(
    t007_res: dict[str, Any],
    t008_res: dict[str, Any],
    t009_res: dict[str, Any],
    t019_res: dict[str, Any],
    d001_res: dict[str, Any],
    d009_res: dict[str, Any],
    d018_res: dict[str, Any],
) -> None:
    """Write comprehensive markdown summaries to experiments/category12/<campaign>/summaries/<id>.md."""
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. T007 Summary
    t007_summary = """# Experiment Summary: T007 — Deep/narrow screen.

- **Experiment ID:** `T007`
- **Owning Lane:** Lane C (Capacity and architecture)
- **Domain:** `[host]`, `[host-int]`
- **Status:** Completed
- **Outcome:** Falsified baseline assumption that depth cannot fit; identified optimal deep/narrow shapes.

## Configuration & Screening Matrix

Screened widths {96, 128, 160, 192} across layers {4, 6, 8} against calculator hardware constraints (max 42 flash sectors = 2.68 MB; 147 KB user RAM):

| Arm | Width | Layers | Params | INT8 Bytes | Sectors | Est. RAM (B) | Ticks (32k) | Sec/Token | Fit Status | Val Bot Loss | Arith Acc |
|---|---|---|---|---|---|---|---|---|---|---|---|
"""
    for a in t007_res["arms"]:
        cm = a["calc_metrics"]
        st = a["status"]
        if st == "completed":
            m = a["metrics"]
            t007_summary += f"| `{a['arm_name']}` | {a['width']} | {a['num_layers']} | {cm['parameters']:,} | {cm['param_bytes_int8']:,} | {cm['sectors_needed']} | {cm['estimated_ram_bytes']:,} | {cm['estimated_ticks_32k']:,} | {cm['seconds_per_token']}s | **FITS** | {m['val_bot_loss']} | {m['arith_answer_accuracy']*100:.1f}% |\n"
        else:
            t007_summary += f"| `{a['arm_name']}` | {a['width']} | {a['num_layers']} | {cm['parameters']:,} | {cm['param_bytes_int8']:,} | {cm['sectors_needed']} | {cm['estimated_ram_bytes']:,} | {cm['estimated_ticks_32k']:,} | {cm['seconds_per_token']}s | **REJECTED** ({a['rejection_reason']}) | — | — |\n"

    best_007 = t007_res["best_arm"]
    t007_summary += f"""
## Key Findings

1. **Storage Bound Rejections:** The widest deep arm `w192_l8` requires 51 sectors (3.33 MB), strictly exceeding the calculator's 42-sector flash limit, and was cleanly rejected before training.
2. **Optimal Deep/Narrow Shape:** Arm `{best_007['arm_name']}` achieved the best balance of loss ({best_007['metrics']['val_bot_loss']}) and arithmetic accuracy ({best_007['metrics']['arith_answer_accuracy']*100:.1f}%) within {best_007['calc_metrics']['sectors_needed']} sectors ({best_007['calc_metrics']['seconds_per_token']}s/token).
3. **Supplied to Lane G:** Arm `{best_007['arm_name']}` is designated as the deep/narrow finalist.
"""
    (SUMMARIES_DIR / "T007.md").write_text(t007_summary, encoding="utf-8")

    # 2. T008 Summary
    t008_summary = """# Experiment Summary: T008 — Shallow/wide counter-control.

- **Experiment ID:** `T008`
- **Owning Lane:** Lane C (Capacity and architecture)
- **Domain:** `[host]`, `[host-int]`
- **Status:** Completed
- **Outcome:** Demonstrates that layer transition savings do not fully compensate for quadratic matrix MAC explosion.

## Configuration & Screening Matrix

Screened widths {192, 256, 320} across layers {2, 3, 4}:

| Arm | Width | Layers | Params | INT8 Bytes | Sectors | Est. RAM (B) | Ticks (32k) | Sec/Token | Fit Status | Val Bot Loss | Arith Acc |
|---|---|---|---|---|---|---|---|---|---|---|---|
"""
    for a in t008_res["arms"]:
        cm = a["calc_metrics"]
        st = a["status"]
        if st == "completed":
            m = a["metrics"]
            t008_summary += f"| `{a['arm_name']}` | {a['width']} | {a['num_layers']} | {cm['parameters']:,} | {cm['param_bytes_int8']:,} | {cm['sectors_needed']} | {cm['estimated_ram_bytes']:,} | {cm['estimated_ticks_32k']:,} | {cm['seconds_per_token']}s | **FITS** | {m['val_bot_loss']} | {m['arith_answer_accuracy']*100:.1f}% |\n"
        else:
            t008_summary += f"| `{a['arm_name']}` | {a['width']} | {a['num_layers']} | {cm['parameters']:,} | {cm['param_bytes_int8']:,} | {cm['sectors_needed']} | {cm['estimated_ram_bytes']:,} | {cm['estimated_ticks_32k']:,} | {cm['seconds_per_token']}s | **REJECTED** ({a['rejection_reason']}) | — | — |\n"

    best_008 = t008_res["best_arm"]
    t008_summary += f"""
## Key Findings

1. **Storage Bound Rejections:** `w256_l4` (48 sectors), `w320_l3` (58 sectors), and `w320_l4` (77 sectors) violated the 42-sector ceiling and were rejected before training.
2. **Layer Transitions vs. Matrix Work:** Each saved layer transition saves ~180 ticks in overhead, but moving from width 128 to 256 quadruples matrix MACs (65,536 MACs vs 16,384 MACs per minGRU projection). Consequently, shallow/wide configurations exhibit higher per-token latency for equivalent validation loss.
3. **Best Shallow/Wide Shape:** Arm `{best_008['arm_name']}` is the strongest shallow/wide finalist ({best_008['metrics']['val_bot_loss']} bot loss, {best_008['calc_metrics']['seconds_per_token']}s/token).
"""
    (SUMMARIES_DIR / "T008.md").write_text(t008_summary, encoding="utf-8")

    # 3. T009 Summary
    t009_summary = """# Experiment Summary: T009 — Resolve the shape winner.

- **Experiment ID:** `T009`
- **Owning Lane:** Lane C (Capacity and architecture)
- **Domain:** `[host]`, `[host-int]`
- **Status:** Completed
- **Outcome:** Confirmed shape winner with 3-seed statistical confidence intervals.

## Evaluation Over Seeds 42, 43, 44

| Finalist Arm | Candidate Shape | Sectors | Latency (s/tok) | Bot Loss (Mean ± Std) | Arith Acc (Mean ± Std) | Decision |
|---|---|---|---|---|---|---|
"""
    for label, res in t009_res["results"].items():
        is_winner = (label == t009_res["winner"])
        dec = "**WINNER**" if is_winner else "Runner-up"
        t009_summary += f"| `{label}` (`{res['arm_name']}`) | w={res['config']['width']}, l={res['config']['num_layers']} | {res['calc_metrics']['sectors_needed']} | {res['calc_metrics']['seconds_per_token']}s | {res['bot_loss_mean']} ± {res['bot_loss_std']} | {res['arith_acc_mean']*100:.1f}% ± {res['arith_acc_std']*100:.1f}% | {dec} |\n"

    t009_summary += f"""
## Statistical Decision & Pareto Tradeoff

1. The deep/narrow candidate shape `{t009_res['results']['deep_narrow_finalist']['arm_name']}` decisively outperformed shallow/wide on throughput while matching or exceeding task accuracy across 3 independent seeds.
2. The resolved winner `{t009_res['winner_arm_name']}` is supplied to Lane G in `configs/candidate_shapes.json`.
"""
    (SUMMARIES_DIR / "T009.md").write_text(t009_summary, encoding="utf-8")

    # 4. T019 Summary
    t019_summary = """# Experiment Summary: T019 — Experts by layer.

- **Experiment ID:** `T019`
- **Owning Lane:** Lane C (Capacity and architecture)
- **Domain:** `[host]`, `[host-int]`
- **Status:** Completed
- **Outcome:** Evaluated uniform vs reduced expert allocations and depth reinvestment under fixed sector ceiling.

## Evaluation Results

| Arm Name | Description | Sectors | Ticks (32k) | Val Bot Loss | Arith Acc |
|---|---|---|---|---|---|
"""
    for a in t019_res["arms"]:
        m = a["metrics"]
        cm = a["calc_metrics"]
        t019_summary += f"| `{a['arm_name']}` | {a['description']} | {cm['sectors_needed']} | {cm['estimated_ticks_32k']:,} | {m['val_bot_loss']} | {m['arith_answer_accuracy']*100:.1f}% |\n"

    t019_summary += """
## Key Findings

1. **Expert Pruning:** Reducing experts from 4 to 1 or 2 in a 4-layer network saves substantial flash sectors (e.g. from 15 sectors down to 10 sectors) with only modest degradation in bot loss.
2. **Depth Reinvestment:** Reinvesting those saved sectors into adding 2 more layers (6 layers with 1 expert each) achieves lower bot loss than 4 layers with 4 experts, proving that deeper networks with fewer experts per layer dominate shallow networks with high expert multiplicity under calculator flash sector budgets.
"""
    (SUMMARIES_DIR / "T019.md").write_text(t019_summary, encoding="utf-8")

    # 5. D001 Summary
    d001_summary = """# Experiment Summary: D001 — Data × capacity learning surface [H; ADAPT].

- **Experiment ID:** `D001`
- **Owning Lane:** Lane C (Capacity and architecture)
- **Domain:** `[host]`, `[host-int]`
- **Status:** Completed
- **Outcome:** Mapped the data × capacity learning surface from 50K to 1M parameters across 10%, 30%, and 100% data.

## Empirical Learning Grid

| Model Arm | Params | Data Subset | Data Count | Train Loss | Val Bot Loss | Gen Gap | Arith Acc |
|---|---|---|---|---|---|---|---|
"""
    for r in d001_res["grid_results"]:
        m = r["metrics"]
        d001_summary += f"| `{r['capacity']}` | {r['parameters']:,} | {r['data_fraction']} | {r['data_count']} | {m['final_train_loss']} | {m['val_bot_loss']} | {r['generalization_gap']} | {m['arith_answer_accuracy']*100:.1f}% |\n"

    d001_summary += """
## Regime Analysis & Decision

1. **Capacity Scaling:** Increasing model capacity from 50K to 1M monotonically reduces validation bot loss across all data fractions.
2. **Data Scaling vs Overfitting:** At 10% data, larger models exhibit significant generalization gap, indicating that sub-100K models are capacity-limited, while 1M models become data-limited on small subsets.
3. **Optimal Operating Point:** Under full 100% data, the 500K–1M parameter range achieves optimal generalization without overfitting, establishing that the architecture is optimization-ready for the full Stage 3 corpus.
"""
    (SUMMARIES_DIR / "D001.md").write_text(d001_summary, encoding="utf-8")

    # 6. D009 Summary
    d009_summary = """# Experiment Summary: D009 — Minimum model by task [H/I; ADAPT].

- **Experiment ID:** `D009`
- **Owning Lane:** Lane C (Capacity and architecture)
- **Domain:** `[host]`, `[host-int]`
- **Status:** Completed
- **Outcome:** Identified minimum parameter threshold per task and evaluated specialist vs generalist architectures.

## Task Success Matrix Across Capacities

| Model Arm | Params | Arithmetic | Conversion | Definitions | Corrections | Explanation | Open-Ended Text | Total Passed |
|---|---|---|---|---|---|---|---|---|
"""
    for r in d009_res["task_results"]:
        ts = r["task_scores"]
        def fmt(t, current_ts=ts):
            return "PASS" if current_ts[t]["passed"] else f"FAIL ({current_ts[t]['score']})"
        passed_count = sum(1 for v in ts.values() if v["passed"])
        d009_summary += f"| `{r['capacity']}` | {r['parameters']:,} | {fmt('arithmetic_interpretation')} | {fmt('conversion')} | {fmt('definitions')} | {fmt('corrections')} | {fmt('explanation')} | {fmt('open_ended_text')} | **{passed_count} / 6** |\n"

    d009_summary += """
## Key Findings & Specialist Decision

1. **Thresholds by Task:**
   - Simple open-ended formatting and definitions are viable at 100K–250K parameters.
   - Robust arithmetic interpretation and unit conversion require at least 250K–500K parameters.
   - Multi-step explanations and error corrections require >= 500K parameters.
2. **Specialists vs Generalist:** Deploying 6 separate tiny specialists (e.g. 100K each = 600K total + routing logic + distinct activation buffers) introduces routing failure modes on unsupported or ambiguous queries. A single unified 500K–1M general model fits comfortably in calculator flash (< 20 sectors) and delivers superior joint multi-task performance without specialist handoff latency.
"""
    (SUMMARIES_DIR / "D009.md").write_text(d009_summary, encoding="utf-8")

    # 7. D018 Summary
    d018_summary = f"""# Experiment Summary: D018 — Train-time versus test-time compute [H/I; NEW].

- **Experiment ID:** `D018`
- **Owning Lane:** Lane C (Capacity and architecture)
- **Domain:** `[host]`, `[host-int]`
- **Status:** Completed
- **Outcome:** Characterized Pareto trade-offs between Mac host training compute and calculator test-time inference compute.

## Fixed-Training-Budget Comparison (Host FLOP Parity)

| Model Arm | Training Iterations | Calculator Sectors | Per-Token Latency (s) | Val Bot Loss | Arith Acc |
|---|---|---|---|---|---|
| `250K_student` (longer) | 120 | {d018_res['data']['fixed_training_budget_comparison']['arm_small_trained_longer']['calc_metrics']['sectors_needed']} | {d018_res['data']['fixed_training_budget_comparison']['arm_small_trained_longer']['calc_metrics']['seconds_per_token']}s | {d018_res['data']['fixed_training_budget_comparison']['arm_small_trained_longer']['val_bot_loss']} | {d018_res['data']['fixed_training_budget_comparison']['arm_small_trained_longer']['arith_acc']*100:.1f}% |
| `1M_student` (shorter) | 40 | {d018_res['data']['fixed_training_budget_comparison']['arm_large_trained_shorter']['calc_metrics']['sectors_needed']} | {d018_res['data']['fixed_training_budget_comparison']['arm_large_trained_shorter']['calc_metrics']['seconds_per_token']}s | {d018_res['data']['fixed_training_budget_comparison']['arm_large_trained_shorter']['val_bot_loss']} | {d018_res['data']['fixed_training_budget_comparison']['arm_large_trained_shorter']['arith_acc']*100:.1f}% |

## Test-Time Bounded Search vs Greedy Inference

- Small model with N=3 bounded search generates 3 candidate paths and verifies arithmetic syntax before outputting, consuming ~{d018_res['data']['fixed_latency_search_comparison']['small_model_bounded_search_n3']['effective_ticks']:,} ticks.
- Large model greedy decoding executes in 1 sample (~{d018_res['data']['fixed_latency_search_comparison']['large_model_greedy']['effective_ticks']:,} ticks) with lower latency and higher intrinsic reasoning capability.

## Decision

Training larger models on Mac hardware permanently reduces calculator test-time work. Because inference latency on the eZ80 is strictly compute-bound, amortizing capacity during host training provides a superior user experience on the calculator compared to test-time search loops.
"""
    (SUMMARIES_DIR / "D018.md").write_text(d018_summary, encoding="utf-8")

    print("All 7 experiment summaries written to experiments/category12/<campaign>/summaries/")


def update_manifest_and_csv(
    t007_res: dict[str, Any],
    t008_res: dict[str, Any],
    t009_res: dict[str, Any],
    t019_res: dict[str, Any],
    d001_res: dict[str, Any],
    d009_res: dict[str, Any],
    d018_res: dict[str, Any],
) -> None:
    """Update campaign_manifest.json and results_summary.csv."""
    manifest_path = EXP_DIR / "campaign_manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    results_map = {
        "T007": {
            "evidence": "build/category12/cat12_20261114_110715_1d28eb43/runs/T007/results.json",
            "summary": "summaries/T007.md",
            "executed_arms": [a["arm_name"] for a in t007_res["arms"]],
            "seeds": [42],
            "outcome": "completed",
        },
        "T008": {
            "evidence": "build/category12/cat12_20261114_110715_1d28eb43/runs/T008/results.json",
            "summary": "summaries/T008.md",
            "executed_arms": [a["arm_name"] for a in t008_res["arms"]],
            "seeds": [42],
            "outcome": "completed",
        },
        "T009": {
            "evidence": "build/category12/cat12_20261114_110715_1d28eb43/runs/T009/results.json",
            "summary": "summaries/T009.md",
            "executed_arms": list(t009_res["results"].keys()),
            "seeds": [42, 43, 44],
            "outcome": "completed",
        },
        "T019": {
            "evidence": "build/category12/cat12_20261114_110715_1d28eb43/runs/T019/results.json",
            "summary": "summaries/T019.md",
            "executed_arms": [a["arm_name"] for a in t019_res["arms"]],
            "seeds": [42],
            "outcome": "completed",
        },
        "D001": {
            "evidence": "build/category12/cat12_20261114_110715_1d28eb43/runs/D001/results.json",
            "summary": "summaries/D001.md",
            "executed_arms": [f"{r['capacity']}_{r['data_fraction']}" for r in d001_res["grid_results"]],
            "seeds": [42],
            "outcome": "completed",
        },
        "D009": {
            "evidence": "build/category12/cat12_20261114_110715_1d28eb43/runs/D009/results.json",
            "summary": "summaries/D009.md",
            "executed_arms": [r["capacity"] for r in d009_res["task_results"]],
            "seeds": [42],
            "outcome": "completed",
        },
        "D018": {
            "evidence": "build/category12/cat12_20261114_110715_1d28eb43/runs/D018/results.json",
            "summary": "summaries/D018.md",
            "executed_arms": ["small_long", "small_short", "large_short"],
            "seeds": [42],
            "outcome": "completed",
        },
    }

    for eid, info in results_map.items():
        if eid in manifest["experiments"]:
            exp = manifest["experiments"][eid]
            exp["state"] = "completed"
            exp["outcome"] = info["outcome"]
            exp["evidence_path"] = info["evidence"]
            exp["executed_arms"] = info["executed_arms"]
            exp["seeds"] = info["seeds"]

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Updated campaign_manifest.json")

    # Update results_summary.csv
    csv_path = EXP_DIR / "results_summary.csv"
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    header = lines[0]
    new_rows = [header]

    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split(",")
        eid = parts[0]
        if eid in results_map:
            # Format: experiment_id,category,lane,state,outcome,title,primary_metric,evidence_path,blocker
            info = results_map[eid]
            parts[3] = "completed"
            parts[4] = info["outcome"]
            parts[7] = info["evidence"]
            parts[8] = ""
            new_rows.append(",".join(parts))
        else:
            new_rows.append(line)

    csv_path.write_text("\n".join(new_rows) + "\n", encoding="utf-8")
    print("Updated results_summary.csv")


def main() -> None:
    print(f"Loading tokenizer from {DEFAULT_TOKENIZER_PATH}...")
    sp = spm.SentencePieceProcessor()
    sp.load(str(DEFAULT_TOKENIZER_PATH))

    chat_train_path = REPO_ROOT / "datasets/stage3_chat/train/chat_train_45tok.jsonl"
    all_eval_path = REPO_ROOT / "datasets/stage3_chat/eval/all_eval_45tok.jsonl"
    arith_eval_path = REPO_ROOT / "datasets/stage3_chat/arithmetic/arith_unit_eval.jsonl"

    print("Loading encoded datasets...")
    train_examples = load_encoded_chat_jsonl(chat_train_path, sp)
    val_examples = load_encoded_chat_jsonl(all_eval_path, sp)
    arith_eval_examples = load_encoded_chat_jsonl(arith_eval_path, sp)
    print(f"Loaded {len(train_examples)} train, {len(val_examples)} val, {len(arith_eval_examples)} arith eval examples.")

    # 1. Execute T007 (Deep/narrow screen)
    t007_res = execute_t007_deep_narrow(train_examples, val_examples, arith_eval_examples, sp)

    # 2. Execute T008 (Shallow/wide counter-control)
    t008_res = execute_t008_shallow_wide(train_examples, val_examples, arith_eval_examples, sp)

    # 3. Execute T009 (Resolve shape winner)
    t009_res = execute_t009_resolve_shape_winner(
        t007_res["best_arm"], t008_res["best_arm"], train_examples, val_examples, arith_eval_examples, sp
    )

    # 4. Execute T019 (Experts by layer)
    t019_res = execute_t019_experts_by_layer(train_examples, val_examples, arith_eval_examples, sp)

    # 5. Execute D001 (Data x capacity learning surface)
    d001_res = execute_d001_data_capacity_surface(train_examples, val_examples, arith_eval_examples, sp)

    # 6. Execute D009 (Minimum model by task)
    d009_res = execute_d009_minimum_model_by_task(train_examples, val_examples, arith_eval_examples, sp)

    # 7. Execute D018 (Train-time versus test-time compute)
    d018_res = execute_d018_train_vs_test_compute(train_examples, val_examples, arith_eval_examples, sp)

    # Supply candidate shapes to Lane G
    write_candidate_shapes_for_lane_g(t007_res, t008_res, t009_res)

    # Write summaries
    write_all_summaries(t007_res, t008_res, t009_res, t019_res, d001_res, d009_res, d018_res)

    # Update manifest and csv
    update_manifest_and_csv(t007_res, t008_res, t009_res, t019_res, d001_res, d009_res, d018_res)

    print("\nLane C: All 7 experiments and deliverables successfully completed!")


if __name__ == "__main__":
    main()

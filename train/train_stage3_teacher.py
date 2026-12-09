"""S3-T08 (E029): Stage 3 22.3M-parameter Llama-style teacher pretraining on SimpleStories (tok_v1, PyTorch MPS).

Architecture: llama2.c model.py (third_party/llama2.c, MIT) with Stage 3 teacher hyperparameters:
dim=512, n_layers=8, n_heads=8, n_kv_heads=2, hidden_dim=1408, vocab_size=1024, max_seq_len=128, tied embeddings (22,303,232 parameters).
Data: datasets/stage3_tok_v1/{train,valid}_tokens_uint16.bin (memory-mapped uint16).
Supports checkpoint resume and writes a DONE file with final metrics when finished (docs/STAGE3_RUNBOOK.md section 6).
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
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "third_party/llama2.c"))
from model import ModelArgs, Transformer

DATASET_DIRECTORY = REPOSITORY_ROOT / "datasets/stage3_tok_v1"
TRAIN_TOKENS_PATH = DATASET_DIRECTORY / "train_tokens_uint16.bin"
VALID_TOKENS_PATH = DATASET_DIRECTORY / "valid_tokens_uint16.bin"
MODEL_ARGUMENTS = {
    "dim": 512,
    "n_layers": 8,
    "n_heads": 8,
    "n_kv_heads": 2,
    "vocab_size": 1024,
    "hidden_dim": 1408,
    "multiple_of": 128,
    "max_seq_len": 128,
    "dropout": 0.0,
}
SEQUENCE_LENGTH = 128
WARMUP_ITERATIONS = 100
PEAK_LEARNING_RATE = 1e-3
MINIMUM_LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.1
VALIDATION_BATCHES = 20
VALIDATION_SEED = 20261112


def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_stage3_teacher_model() -> Transformer:
    return Transformer(ModelArgs(**MODEL_ARGUMENTS))


def sample_training_batch(
    tokens: np.ndarray,
    batch_size: int,
    generator: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows of SEQUENCE_LENGTH + 1 tokens: inputs are first SEQUENCE_LENGTH, targets the next."""
    start_positions = generator.integers(0, tokens.size - SEQUENCE_LENGTH - 1, size=batch_size)
    window_indices = start_positions[:, None] + np.arange(SEQUENCE_LENGTH + 1)[None, :]
    windows = tokens[window_indices].astype(np.int64)
    return (
        torch.from_numpy(np.ascontiguousarray(windows[:, :-1])),
        torch.from_numpy(np.ascontiguousarray(windows[:, 1:])),
    )


def learning_rate_at_iteration(iteration: int, total_iterations: int) -> float:
    warmup = min(WARMUP_ITERATIONS, max(1, total_iterations // 5))
    if iteration < warmup:
        return PEAK_LEARNING_RATE * (iteration + 1) / warmup
    progress = (iteration - warmup) / max(1, total_iterations - warmup)
    return MINIMUM_LEARNING_RATE + 0.5 * (PEAK_LEARNING_RATE - MINIMUM_LEARNING_RATE) * (
        1.0 + math.cos(math.pi * progress)
    )


@torch.no_grad()
def evaluate_validation_loss(
    model: Transformer,
    valid_tokens: np.ndarray,
    device: str,
    batch_size: int,
) -> float:
    generator = np.random.default_rng(VALIDATION_SEED)
    model.eval()
    losses = []
    for _ in range(VALIDATION_BATCHES):
        inputs, targets = sample_training_batch(valid_tokens, batch_size, generator)
        model(inputs.to(device), targets.to(device))
        losses.append(float(model.last_loss))
    model.train()
    return float(np.mean(losses))


def write_loss_curve_svg(points: list[tuple[int, float, float]], svg_path: Path) -> None:
    """Write a self-contained SVG plot of train and validation loss across iterations."""
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 720, 420
    pad_left, pad_right, pad_top, pad_bottom = 65, 30, 35, 50
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    if not points:
        points = [(0, 6.93, 6.93)]
    max_iter = max(1, max(it for it, _, _ in points))
    all_losses = [val for _, tr, va in points for val in (tr, va)]
    y_min = max(0.0, math.floor(min(all_losses) * 2.0) / 2.0 - 0.2)
    y_max = math.ceil(max(all_losses) * 2.0) / 2.0 + 0.2
    if y_max <= y_min:
        y_max = y_min + 1.0

    def x_px(it: int) -> float:
        return pad_left + (it / max_iter) * plot_w

    def y_px(loss: float) -> float:
        return pad_top + (1.0 - (loss - y_min) / (y_max - y_min)) * plot_h

    train_poly = " ".join(f"{x_px(it):.1f},{y_px(tr):.1f}" for it, tr, _ in points)
    val_poly = " ".join(f"{x_px(it):.1f},{y_px(va):.1f}" for it, _, va in points)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        (
            f'<text x="{width / 2:.1f}" y="22" text-anchor="middle" font-family="monospace" font-size="14" font-weight="bold">'
            "E029 Stage 3 Teacher Pretraining Loss (SimpleStories tok_v1, [host])</text>"
        ),
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{height - pad_bottom}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{pad_left}" y1="{height - pad_bottom}" x2="{width - pad_right}" y2="{height - pad_bottom}" stroke="#333" stroke-width="1.5"/>',
    ]

    for i in range(6):
        y_val = y_min + (y_max - y_min) * i / 5.0
        yp = y_px(y_val)
        lines.append(
            f'<line x1="{pad_left}" y1="{yp:.1f}" x2="{width - pad_right}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{pad_left - 8}" y="{yp + 4:.1f}" text-anchor="end" font-family="monospace" font-size="11">{y_val:.2f}</text>'
        )

    for i in range(6):
        x_val = round(max_iter * i / 5.0)
        xp = x_px(x_val)
        lines.append(
            f'<line x1="{xp:.1f}" y1="{pad_top}" x2="{xp:.1f}" y2="{height - pad_bottom}" stroke="#f3f4f6" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{xp:.1f}" y="{height - pad_bottom + 18}" text-anchor="middle" font-family="monospace" font-size="11">{x_val}</text>'
        )

    lines.extend(
        [
            f'<polyline fill="none" stroke="#93c5fd" stroke-width="2" points="{train_poly}"/>',
            f'<polyline fill="none" stroke="#1d4ed8" stroke-width="2.5" points="{val_poly}"/>',
            f'<text x="{width / 2:.1f}" y="{height - 10}" text-anchor="middle" font-family="monospace" font-size="12">Iteration</text>',
            (
                f'<text x="16" y="{height / 2:.1f}" text-anchor="middle" font-family="monospace" font-size="12" '
                f'transform="rotate(-90 16 {height / 2:.1f})">Cross-Entropy Loss (nats)</text>'
            ),
            f'<rect x="{width - 210}" y="{pad_top + 10}" width="170" height="48" fill="#ffffff" stroke="#d1d5db"/>',
            f'<line x1="{width - 198}" y1="{pad_top + 26}" x2="{width - 172}" y2="{pad_top + 26}" stroke="#93c5fd" stroke-width="2"/>',
            f'<text x="{width - 164}" y="{pad_top + 30}" font-family="monospace" font-size="11">Train batch loss</text>',
            f'<line x1="{width - 198}" y1="{pad_top + 44}" x2="{width - 172}" y2="{pad_top + 44}" stroke="#1d4ed8" stroke-width="2.5"/>',
            f'<text x="{width - 164}" y="{pad_top + 48}" font-family="monospace" font-size="11">Validation loss</text>',
            "</svg>",
        ]
    )
    svg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPOSITORY_ROOT / "build/S3-T08/teacher_pretrained.pt",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=REPOSITORY_ROOT / "build/S3-T08/train_log.jsonl",
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=REPOSITORY_ROOT / "experiments/E029_teacher_pretraining",
    )
    parser.add_argument("--seed", type=int, default=20261112)
    arguments = parser.parse_args()
    if arguments.iterations < 1:
        raise ValueError(f"iterations must be positive, got {arguments.iterations}")

    torch.manual_seed(arguments.seed)
    device = choose_device()
    train_tokens = np.memmap(TRAIN_TOKENS_PATH, dtype="<u2", mode="r")
    valid_tokens = np.memmap(VALID_TOKENS_PATH, dtype="<u2", mode="r")
    model = build_stage3_teacher_model().to(device)
    parameter_count = sum(p.numel() for p in set(model.parameters()))
    optimizer = model.configure_optimizers(WEIGHT_DECAY, PEAK_LEARNING_RATE, (0.9, 0.95), device)

    start_iteration = 0
    best_validation_loss = float("inf")
    eval_history: list[dict[str, float | int]] = []

    arguments.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    arguments.log.parent.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = arguments.checkpoint.with_name(arguments.checkpoint.stem + "_last.pt")
    done_path = arguments.checkpoint.parent / "DONE"

    if last_ckpt_path.exists():
        saved = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model_state_dict"])
        if "optimizer_state_dict" in saved:
            optimizer.load_state_dict(saved["optimizer_state_dict"])
        start_iteration = int(saved.get("iteration", -1)) + 1
        best_validation_loss = float(saved.get("best_validation_loss", float("inf")))
        eval_history = list(saved.get("eval_history", []))

    batch_generator = np.random.default_rng(arguments.seed + start_iteration)
    log_file = arguments.log.open("a", encoding="utf-8")

    started_at = time.time()
    if start_iteration == 0:
        initial_val_loss = evaluate_validation_loss(model, valid_tokens, device, arguments.batch_size)
        best_validation_loss = initial_val_loss
        eval_record = {
            "iteration": 0,
            "tokens_seen": 0,
            "train_loss": round(initial_val_loss, 4),
            "validation_loss": round(initial_val_loss, 4),
            "learning_rate": round(learning_rate_at_iteration(0, arguments.iterations), 6),
            "elapsed_sec": round(time.time() - started_at, 2),
        }
        eval_history.append(eval_record)
        log_file.write(
            json.dumps(
                {
                    "event": "start",
                    "device": device,
                    "parameters": parameter_count,
                    "iterations": arguments.iterations,
                    "batch_size": arguments.batch_size,
                    "initial_validation_loss": round(initial_val_loss, 4),
                }
            )
            + "\n"
        )
        log_file.flush()

    last_checkpoint_wall = time.time()
    tokens_per_step = arguments.batch_size * SEQUENCE_LENGTH

    for iteration in range(start_iteration, arguments.iterations):
        lr = learning_rate_at_iteration(iteration, arguments.iterations)
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = lr
        inputs, targets = sample_training_batch(train_tokens, arguments.batch_size, batch_generator)
        model(inputs.to(device), targets.to(device))
        train_loss_val = float(model.last_loss.detach().cpu())
        optimizer.zero_grad(set_to_none=True)
        model.last_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        step_num = iteration + 1
        if step_num % 50 == 0 or step_num == 1:
            elapsed = time.time() - started_at
            log_file.write(
                json.dumps(
                    {
                        "event": "train",
                        "iteration": step_num,
                        "tokens_seen": step_num * tokens_per_step,
                        "train_loss": round(train_loss_val, 4),
                        "lr": round(lr, 6),
                        "seconds": round(elapsed, 2),
                    }
                )
                + "\n"
            )
            log_file.flush()

        is_last_iteration = step_num == arguments.iterations
        should_eval = (step_num % arguments.eval_every == 0) or is_last_iteration
        should_periodic_save = (time.time() - last_checkpoint_wall) >= 1800.0

        if should_eval or should_periodic_save:
            validation_loss = evaluate_validation_loss(model, valid_tokens, device, arguments.batch_size)
            elapsed = time.time() - started_at
            eval_record = {
                "iteration": step_num,
                "tokens_seen": step_num * tokens_per_step,
                "train_loss": round(train_loss_val, 4),
                "validation_loss": round(validation_loss, 4),
                "learning_rate": round(lr, 6),
                "elapsed_sec": round(elapsed, 2),
            }
            eval_history.append(eval_record)
            log_file.write(json.dumps({"event": "validation", **eval_record}) + "\n")
            log_file.flush()

            state_payload = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "model_arguments": MODEL_ARGUMENTS,
                "iteration": iteration,
                "validation_loss": validation_loss,
                "best_validation_loss": min(best_validation_loss, validation_loss),
                "eval_history": eval_history,
                "parameter_count": parameter_count,
            }
            torch.save(state_payload, last_ckpt_path)
            if validation_loss <= best_validation_loss:
                best_validation_loss = validation_loss
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_arguments": MODEL_ARGUMENTS,
                        "iteration": step_num,
                        "validation_loss": validation_loss,
                        "parameter_count": parameter_count,
                    },
                    arguments.checkpoint,
                )
            last_checkpoint_wall = time.time()

    total_seconds = round(time.time() - started_at, 2)
    tokens_per_sec = round((arguments.iterations * tokens_per_step) / max(1e-6, total_seconds), 1)
    done_summary = {
        "status": "done",
        "device": device,
        "parameter_count": parameter_count,
        "iterations": arguments.iterations,
        "batch_size": arguments.batch_size,
        "sequence_length": SEQUENCE_LENGTH,
        "tokens_seen": arguments.iterations * tokens_per_step,
        "initial_validation_loss": eval_history[0]["validation_loss"],
        "final_validation_loss": eval_history[-1]["validation_loss"],
        "best_validation_loss": round(best_validation_loss, 4),
        "elapsed_sec": total_seconds,
        "tokens_per_sec": tokens_per_sec,
        "checkpoint": str(arguments.checkpoint),
    }
    done_path.write_text(json.dumps(done_summary, indent=2) + "\n", encoding="utf-8")
    log_file.write(json.dumps({"event": "done", **done_summary}) + "\n")
    log_file.close()

    if arguments.experiment_dir is not None:
        exp_dir = arguments.experiment_dir
        exp_dir.mkdir(parents=True, exist_ok=True)
        with (exp_dir / "results.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "iteration",
                    "tokens_seen",
                    "train_loss",
                    "validation_loss",
                    "learning_rate",
                    "elapsed_sec",
                ],
            )
            writer.writeheader()
            writer.writerows(eval_history)
        (exp_dir / "configuration.json").write_text(
            json.dumps(
                {
                    "experiment_id": "E029_teacher_pretraining",
                    "label": "[host]",
                    "seed": arguments.seed,
                    "device": device,
                    "model_arguments": MODEL_ARGUMENTS,
                    "parameter_count": parameter_count,
                    "iterations": arguments.iterations,
                    "batch_size": arguments.batch_size,
                    "sequence_length": SEQUENCE_LENGTH,
                    "warmup_iterations": WARMUP_ITERATIONS,
                    "peak_learning_rate": PEAK_LEARNING_RATE,
                    "minimum_learning_rate": MINIMUM_LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "validation_batches": VALIDATION_BATCHES,
                    "summary": done_summary,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        points = [
            (int(r["iteration"]), float(r["train_loss"]), float(r["validation_loss"]))
            for r in eval_history
        ]
        write_loss_curve_svg(points, exp_dir / "figures/loss_curve.svg")


if __name__ == "__main__":
    main()

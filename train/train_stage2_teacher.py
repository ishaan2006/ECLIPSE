"""P4-T05: Stage 2 teacher, full precision Llama-style model on TinyStories (host, PyTorch MPS).

Architecture: llama2.c model.py (third_party/llama2.c, MIT) with the P4-T05 hyperparameters:
dim 256, 6 layers, 8 heads, 2 KV heads, hidden 640, vocabulary 1024, sequence 256, tied embeddings (about 4.2M parameters).
Data: datasets/tinystories_vocab1024/train_tokens_uint16.bin (memory-mapped, uint16, stories as BOS ... EOS).
Outputs (passed on the command line): checkpoint (.pt, not committed), a log of train and validation loss, and the
greedy samples are written by the caller (see experiments/E022_stage2_teacher_training).

Validation uses a fixed-seed set of windows from the validation tokens, so every evaluation sees the same batches.
"""

import argparse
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

DATASET_DIRECTORY = REPOSITORY_ROOT / "datasets/tinystories_vocab1024"
TRAIN_TOKENS_PATH = DATASET_DIRECTORY / "train_tokens_uint16.bin"
VALID_TOKENS_PATH = DATASET_DIRECTORY / "valid_tokens_uint16.bin"
MODEL_ARGUMENTS = {"dim": 256, "n_layers": 6, "n_heads": 8, "n_kv_heads": 2, "vocab_size": 1024,
                   "hidden_dim": 640, "multiple_of": 128, "max_seq_len": 256, "dropout": 0.0}
SEQUENCE_LENGTH = 256
WARMUP_ITERATIONS = 200
PEAK_LEARNING_RATE = 1e-3
MINIMUM_LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.1
VALIDATION_BATCHES = 20
VALIDATION_SEED = 1234


def choose_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sample_training_batch(tokens: np.ndarray, batch_size: int, generator: np.random.Generator):
    """Random windows of SEQUENCE_LENGTH + 1 tokens: inputs are the first SEQUENCE_LENGTH, targets the next."""
    start_positions = generator.integers(0, tokens.size - SEQUENCE_LENGTH - 1, size=batch_size)
    window_indices = start_positions[:, None] + np.arange(SEQUENCE_LENGTH + 1)[None, :]
    windows = tokens[window_indices].astype(np.int64)
    return torch.from_numpy(np.ascontiguousarray(windows[:, :-1])), torch.from_numpy(np.ascontiguousarray(windows[:, 1:]))


def learning_rate_at_iteration(iteration: int, total_iterations: int) -> float:
    if iteration < WARMUP_ITERATIONS:
        return PEAK_LEARNING_RATE * (iteration + 1) / WARMUP_ITERATIONS
    progress = (iteration - WARMUP_ITERATIONS) / max(1, total_iterations - WARMUP_ITERATIONS)
    return MINIMUM_LEARNING_RATE + 0.5 * (PEAK_LEARNING_RATE - MINIMUM_LEARNING_RATE) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_validation_loss(model: Transformer, valid_tokens: np.ndarray, device: str, batch_size: int) -> float:
    generator = np.random.default_rng(VALIDATION_SEED)
    model.eval()
    losses = []
    for _ in range(VALIDATION_BATCHES):
        inputs, targets = sample_training_batch(valid_tokens, batch_size, generator)
        model(inputs.to(device), targets.to(device))
        losses.append(float(model.last_loss))
    model.train()
    return float(np.mean(losses))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    if arguments.iterations < 1:
        raise ValueError(f"iterations must be positive, got {arguments.iterations}")

    torch.manual_seed(arguments.seed)
    device = choose_device()
    train_tokens = np.memmap(TRAIN_TOKENS_PATH, dtype="<u2", mode="r")
    valid_tokens = np.memmap(VALID_TOKENS_PATH, dtype="<u2", mode="r")
    model = Transformer(ModelArgs(**MODEL_ARGUMENTS)).to(device)
    parameter_count = sum(p.numel() for p in set(model.parameters()))
    optimizer = model.configure_optimizers(WEIGHT_DECAY, PEAK_LEARNING_RATE, (0.9, 0.95), device)
    batch_generator = np.random.default_rng(arguments.seed)

    arguments.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    arguments.log.parent.mkdir(parents=True, exist_ok=True)
    log_file = arguments.log.open("a")
    log_file.write(json.dumps({"event": "start", "device": device, "parameters": parameter_count,
                               "iterations": arguments.iterations, "batch_size": arguments.batch_size}) + "\n")
    log_file.flush()
    started_at = time.time()
    for iteration in range(arguments.iterations):
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate_at_iteration(iteration, arguments.iterations)
        inputs, targets = sample_training_batch(train_tokens, arguments.batch_size, batch_generator)
        model(inputs.to(device), targets.to(device))
        optimizer.zero_grad(set_to_none=True)
        model.last_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if iteration % 50 == 0:
            log_file.write(json.dumps({"event": "train", "iteration": iteration,
                                       "train_loss": float(model.last_loss.detach()),
                                       "seconds": round(time.time() - started_at, 1)}) + "\n")
            log_file.flush()
        is_last_iteration = iteration == arguments.iterations - 1
        if (iteration + 1) % arguments.eval_every == 0 or is_last_iteration:
            validation_loss = evaluate_validation_loss(model, valid_tokens, device, arguments.batch_size)
            log_file.write(json.dumps({"event": "validation", "iteration": iteration,
                                       "validation_loss": validation_loss,
                                       "seconds": round(time.time() - started_at, 1)}) + "\n")
            log_file.flush()
            torch.save({"model_state_dict": model.state_dict(), "model_arguments": MODEL_ARGUMENTS,
                        "iteration": iteration, "validation_loss": validation_loss}, arguments.checkpoint)
    log_file.write(json.dumps({"event": "done", "seconds": round(time.time() - started_at, 1)}) + "\n")
    log_file.close()


if __name__ == "__main__":
    main()

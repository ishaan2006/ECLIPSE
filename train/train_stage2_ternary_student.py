"""P4-T06.3: ternary g128 Stage 2 student initialized from the teacher, with optional Hadamard rotation (E016). Host only.

The student is the teacher architecture (llama2.c model.py) where every block's wq, wk, wv, wo, w1, w2, w3 is replaced by
TernaryGroupLinear. Embeddings and the tied output layer stay full precision.

Hadamard arm (--rotation hadamard), per layer with input size n = 2^k only:
    stored weight  W_rot = W @ diag(D) @ H / n        (H unnormalized Walsh-Hadamard, D fixed random signs)
    forward input  z     = (x * D) @ H                 (equals H D x for a row vector; additions only in the C kernel)
    forward output       = z @ Q(W_rot)^T, which equals W @ x exactly when Q is the identity.
Layers whose input size is not a power of two (w2, input 640) are not rotated in either arm.

Loss: 0.5 * KL(teacher || student) + 0.5 * cross entropy. Validation uses the teacher trainer's fixed windows.
Outputs: checkpoint (.pt, not committed) and a JSON-lines log. The final "done" event carries the sign agreement.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "third_party/llama2.c"))
from model import ModelArgs, Transformer  # llama2.c model code (MIT)
from train_stage2_teacher import (
    MODEL_ARGUMENTS,
    TRAIN_TOKENS_PATH,
    VALID_TOKENS_PATH,
    WEIGHT_DECAY,
    choose_device,
    evaluate_validation_loss,
    sample_training_batch,
)

from reference.fast_walsh_hadamard_transform import walsh_hadamard_matrix_unnormalized
from reference.ternary_group_quantizer import ternary_group_straight_through_quantize

TERNARY_GROUP_SIZE = 128
TERNARY_LINEAR_NAMES = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")
ROTATION_SIGN_SEED = 2026
STUDENT_PEAK_LEARNING_RATE = 3e-4
STUDENT_MINIMUM_LEARNING_RATE = 3e-5
STUDENT_WARMUP_ITERATIONS = 100


def is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


MIRROR_DESCENT_BETA_GROWTH_PER_100_ITERATIONS = 1.1


def mirror_descent_tanh_ternary_values(normalized_grouped: torch.Tensor, beta: float, hard: bool) -> torch.Tensor:
    """Paper ternary map (Ajanthan et al., Table 1) on normalized latent weights.

    Soft (training): 0.5 * (tanh(beta*(theta+0.5)) + tanh(beta*(theta-0.5))), values in (-1, 1).
    Hard (beta to infinity limit, used for the final model): 0.5 * (sign(theta+0.5) + sign(theta-0.5)), values in {-1, 0, +1}.
    """
    if hard:
        return 0.5 * (torch.sign(normalized_grouped + 0.5) + torch.sign(normalized_grouped - 0.5))
    return 0.5 * (torch.tanh(beta * (normalized_grouped + 0.5)) + torch.tanh(beta * (normalized_grouped - 0.5)))


class TernaryGroupLinear(nn.Module):
    """Linear layer with ternary g128 weights.

    quantizer "ste": latent weights, straight-through quantizer (E016, E017 arm c, E018 arm a).
    quantizer "md_tanh": latent weights normalized by the group scale, mirror-descent tanh map (E018 arm b), no rotation.
    rotation "hadamard": stored as W @ diag(D) @ H / n for power-of-two inputs (E016).
    """

    def __init__(self, teacher_weight: torch.Tensor, rotation: str, layer_seed: int, quantizer: str = "ste"):
        super().__init__()
        if rotation not in ("none", "hadamard"):
            raise ValueError(f"rotation must be 'none' or 'hadamard', got {rotation!r}")
        if quantizer not in ("ste", "md_tanh"):
            raise ValueError(f"quantizer must be 'ste' or 'md_tanh', got {quantizer!r}")
        input_size = teacher_weight.shape[1]
        self.quantizer = quantizer
        self.beta = 1.0
        self.hard = False
        self.rotated = rotation == "hadamard" and is_power_of_two(input_size)
        if quantizer == "md_tanh":
            if rotation != "none":
                raise ValueError("md_tanh is run without rotation in E018; rotation must be 'none'")
            output_size = teacher_weight.shape[0]
            grouped = teacher_weight.reshape(output_size, input_size // TERNARY_GROUP_SIZE, TERNARY_GROUP_SIZE)
            scales = grouped.abs().mean(dim=2).clamp_min(1e-8)
            self.register_buffer("group_scales", scales)
            self.weight = nn.Parameter((grouped / scales[:, :, None]).reshape(teacher_weight.shape))
        elif self.rotated:
            generator = np.random.default_rng(layer_seed)
            device = teacher_weight.device
            signs = torch.from_numpy(generator.choice([-1.0, 1.0], size=input_size)).float().to(device)
            hadamard = torch.from_numpy(walsh_hadamard_matrix_unnormalized(input_size)).float().to(device)
            self.register_buffer("sign_vector", signs)
            self.register_buffer("hadamard_matrix", hadamard)
            self.weight = nn.Parameter((teacher_weight * signs[None, :]) @ hadamard / input_size)
        else:
            self.weight = nn.Parameter(teacher_weight.clone())

    def _mirror_descent_weight(self, hard: bool) -> torch.Tensor:
        output_size, input_size = self.weight.shape
        grouped = self.weight.reshape(output_size, input_size // TERNARY_GROUP_SIZE, TERNARY_GROUP_SIZE)
        values = mirror_descent_tanh_ternary_values(grouped, self.beta, hard)
        return (values * self.group_scales[:, :, None]).reshape(output_size, input_size)

    def forward(self, x):
        if self.quantizer == "md_tanh":
            return F.linear(x, self._mirror_descent_weight(self.hard))
        if self.rotated:
            x = (x * self.sign_vector) @ self.hadamard_matrix
        return F.linear(x, ternary_group_straight_through_quantize(self.weight, TERNARY_GROUP_SIZE))

    @torch.no_grad()
    def effective_unrotated_weight(self) -> torch.Tensor:
        """Hard-quantized weight in the original basis: W = Q(W_rot) @ H @ diag(D) for rotated layers."""
        if self.quantizer == "md_tanh":
            return self._mirror_descent_weight(hard=True)
        quantized = ternary_group_straight_through_quantize(self.weight, TERNARY_GROUP_SIZE)
        if not self.rotated:
            return quantized
        return (quantized @ self.hadamard_matrix) * self.sign_vector[None, :]


def convert_teacher_into_ternary_student(model: Transformer, rotation: str, quantizer: str) -> list[TernaryGroupLinear]:
    converted_layers = []
    for layer_index, block in enumerate(model.layers):
        for name in TERNARY_LINEAR_NAMES:
            owner = block.attention if name in ("wq", "wk", "wv", "wo") else block.feed_forward
            original = getattr(owner, name)
            layer_seed = ROTATION_SIGN_SEED + 100 * layer_index + TERNARY_LINEAR_NAMES.index(name)
            replacement = TernaryGroupLinear(original.weight.data, rotation, layer_seed, quantizer)
            setattr(owner, name, replacement)
            converted_layers.append(replacement)
    return converted_layers


def mirror_descent_beta_at_iteration(iteration: int) -> float:
    return MIRROR_DESCENT_BETA_GROWTH_PER_100_ITERATIONS ** (iteration // 100)


def learning_rate_for_student(iteration: int, total_iterations: int, peak_learning_rate: float,
                              minimum_learning_rate: float) -> float:
    if iteration < STUDENT_WARMUP_ITERATIONS:
        return peak_learning_rate * (iteration + 1) / STUDENT_WARMUP_ITERATIONS
    progress = (iteration - STUDENT_WARMUP_ITERATIONS) / max(1, total_iterations - STUDENT_WARMUP_ITERATIONS)
    cosine = 0.5 * (1 + np.cos(np.pi * progress))
    return float(minimum_learning_rate + (peak_learning_rate - minimum_learning_rate) * cosine)


def sign_agreement_with_teacher(student_layers, teacher_model: Transformer) -> dict:
    """Fraction of nonzero effective student weights whose sign matches the teacher weight, per layer and pooled."""
    teacher_layers = []
    for block in teacher_model.layers:
        for name in TERNARY_LINEAR_NAMES:
            teacher_layers.append((block.attention if name in ("wq", "wk", "wv", "wo") else block.feed_forward,
                                   name))
    matches, nonzero_total, zero_code_total, weight_total = 0, 0, 0, 0
    for student_layer, (owner, name) in zip(student_layers, teacher_layers):
        teacher_weight = getattr(owner, name).weight.detach()
        effective = student_layer.effective_unrotated_weight()
        nonzero = effective != 0
        matches += int(((torch.sign(effective) == torch.sign(teacher_weight)) & nonzero).sum())
        nonzero_total += int(nonzero.sum())
        zero_code_total += int((~nonzero).sum())
        weight_total += effective.numel()
    return {"sign_agreement_pooled": matches / nonzero_total,
            "zero_fraction_pooled": zero_code_total / weight_total}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--rotation", choices=("none", "hadamard"), required=True)
    parser.add_argument("--iterations", type=int, required=True, help="0 means post-training quantization only")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--initialization", choices=("teacher", "random"), default="teacher")
    parser.add_argument("--loss", choices=("distillation", "cross_entropy"), default="distillation")
    parser.add_argument("--quantizer", choices=("ste", "md_tanh"), default="ste")
    parser.add_argument("--peak-learning-rate", type=float, default=STUDENT_PEAK_LEARNING_RATE)
    parser.add_argument("--minimum-learning-rate", type=float, default=STUDENT_MINIMUM_LEARNING_RATE)
    arguments = parser.parse_args()
    if arguments.iterations < 0:
        raise ValueError(f"iterations must not be negative, got {arguments.iterations}")
    if arguments.initialization == "random" and arguments.iterations == 0:
        raise ValueError("random initialization with zero iterations would evaluate noise")

    torch.manual_seed(arguments.seed)
    device = choose_device()
    train_tokens = np.memmap(TRAIN_TOKENS_PATH, dtype="<u2", mode="r")
    valid_tokens = np.memmap(VALID_TOKENS_PATH, dtype="<u2", mode="r")

    teacher_state = torch.load(arguments.teacher_checkpoint, map_location=device)
    if teacher_state["model_arguments"] != MODEL_ARGUMENTS:
        raise ValueError("teacher checkpoint architecture differs from MODEL_ARGUMENTS")
    teacher = Transformer(ModelArgs(**MODEL_ARGUMENTS)).to(device)
    teacher.load_state_dict(teacher_state["model_state_dict"])
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    student = Transformer(ModelArgs(**MODEL_ARGUMENTS)).to(device)
    if arguments.initialization == "teacher":
        student.load_state_dict(teacher_state["model_state_dict"])
    student_layers = convert_teacher_into_ternary_student(student, arguments.rotation, arguments.quantizer)
    student.to(device)
    rotated_layer_count = sum(layer.rotated for layer in student_layers)
    parameter_count = sum(p.numel() for p in set(student.parameters()))
    optimizer = student.configure_optimizers(WEIGHT_DECAY, arguments.peak_learning_rate, (0.9, 0.95), device)
    batch_generator = np.random.default_rng(arguments.seed)

    arguments.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    arguments.log.parent.mkdir(parents=True, exist_ok=True)
    log_file = arguments.log.open("a")

    def write_event(event: dict) -> None:
        log_file.write(json.dumps(event) + "\n")
        log_file.flush()

    write_event({"event": "start", "device": device, "rotation": arguments.rotation,
                 "rotated_layers": rotated_layer_count, "ternary_layers": len(student_layers),
                 "parameters": parameter_count, "iterations": arguments.iterations,
                 "batch_size": arguments.batch_size})
    started_at = time.time()
    validation_loss = None
    for iteration in range(arguments.iterations):
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate_for_student(
                iteration, arguments.iterations, arguments.peak_learning_rate, arguments.minimum_learning_rate)
        for student_layer in student_layers:
            student_layer.beta = mirror_descent_beta_at_iteration(iteration)
        inputs, targets = sample_training_batch(train_tokens, arguments.batch_size, batch_generator)
        inputs, targets = inputs.to(device), targets.to(device)
        student_logits = student(inputs, targets)
        cross_entropy = student.last_loss
        if arguments.loss == "cross_entropy":
            loss = cross_entropy
        else:
            with torch.no_grad():
                teacher_logits = teacher(inputs, targets)
            teacher_log_probabilities = F.log_softmax(teacher_logits.reshape(-1, teacher_logits.size(-1)), dim=-1)
            student_log_probabilities = F.log_softmax(student_logits.reshape(-1, student_logits.size(-1)), dim=-1)
            kl_teacher_to_student = F.kl_div(student_log_probabilities, teacher_log_probabilities,
                                             log_target=True, reduction="batchmean")
            loss = 0.5 * kl_teacher_to_student + 0.5 * cross_entropy
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        if iteration % 50 == 0:
            write_event({"event": "train", "iteration": iteration, "loss": float(loss.detach()),
                         "cross_entropy": float(cross_entropy.detach()),
                         "seconds": round(time.time() - started_at, 1)})
        is_last_iteration = iteration == arguments.iterations - 1
        if (iteration + 1) % arguments.eval_every == 0 or is_last_iteration:
            validation_loss = evaluate_validation_loss(student, valid_tokens, device, arguments.batch_size)
            write_event({"event": "validation", "iteration": iteration, "validation_loss": validation_loss,
                         "seconds": round(time.time() - started_at, 1)})
            torch.save({"model_state_dict": student.state_dict(), "model_arguments": MODEL_ARGUMENTS,
                        "rotation": arguments.rotation, "iteration": iteration,
                        "validation_loss": validation_loss}, arguments.checkpoint)
    for student_layer in student_layers:
        student_layer.hard = True
    validation_loss = evaluate_validation_loss(student, valid_tokens, device, arguments.batch_size)
    write_event({"event": "validation_final_hard", "validation_loss": validation_loss,
                 "seconds": round(time.time() - started_at, 1)})
    seconds_total = round(time.time() - started_at, 1)
    agreement = sign_agreement_with_teacher(student_layers, teacher)
    write_event({"event": "done", "seconds": seconds_total,
                 "seconds_per_iteration": round(seconds_total / max(1, arguments.iterations), 4),
                 "final_validation_loss": validation_loss, **agreement})
    log_file.close()


if __name__ == "__main__":
    main()

"""Train, discretize and export the MNIST logic gate network (manual P2-T05). Host only.

Training: each gate holds 16 logits; its relaxed output is the softmax-weighted sum of the 16 relaxed gate
functions (a, b in [0, 1]). Wiring is random and fixed. Gates in layer L read only from layer L-1 (or from
the 768 input bits for the first layer). The last layer's gates are split into 10 equal groups; class score =
group sum / TAU; cross-entropy loss.
Discretization: each gate takes its argmax function. Accuracy is then measured with the byte-level integer
reference (reference/logic_gate_network_reference.py), which the calculator must reproduce.

Run from the repository root:  .venv/bin/python train/train_mnist_logic_gate_network.py
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.logic_gate_network_reference import (
    GATE_FUNCTION_NAMES,
    GATE_RECORD_BYTES,
    INPUT_SIGNAL_COUNT,
    THERMOMETER_THRESHOLDS,
    binarize_pixels_to_thermometer_bytes,
    class_true_counts_from_output_bytes,
    evaluate_gate_network_on_signal_bytes,
    predict_class_first_maximum_wins,
)

MODEL_NAME = "mnist_logic_gate_network"
GATES_PER_LAYER = (8000, 8000, 8000, 8000)
NUMBER_OF_CLASSES = 10
TAU = 10.0
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 0.01
RANDOM_SEED = 0
NUMBER_OF_GOLDEN_CASES = 100
DATASET_DIRECTORY = REPOSITORY_ROOT / "datasets" / "mnist16"
MODEL_DIRECTORY = REPOSITORY_ROOT / "models" / MODEL_NAME


def load_mnist16_split(split_name: str) -> tuple[np.ndarray, np.ndarray]:
    images = np.load(DATASET_DIRECTORY / f"{split_name}_images.npy")
    labels = np.load(DATASET_DIRECTORY / f"{split_name}_labels.npy")
    return images.reshape(len(images), -1).astype(np.uint8), labels.astype(np.int64)


def relaxed_gate_functions(input_a: torch.Tensor, input_b: torch.Tensor) -> torch.Tensor:
    """[batch, gates] inputs in [0, 1] -> [batch, gates, 16] relaxed truth values, in the manual's order."""
    a, b = input_a, input_b
    ab = a * b
    values = [
        torch.zeros_like(a),
        ab,
        a - ab,
        a,
        b - ab,
        b,
        a + b - 2 * ab,
        a + b - ab,
        1 - (a + b - ab),
        1 - (a + b - 2 * ab),
        1 - b,
        1 - b + ab,
        1 - a,
        1 - a + ab,
        1 - ab,
        torch.ones_like(a),
    ]
    return torch.stack(values, dim=-1)


def make_random_layer_wiring(previous_layer_size: int, gates_in_layer: int, rng: np.random.Generator):
    """Local indices into the previous layer's signals. The two inputs of a gate are always distinct."""
    input_a = rng.integers(previous_layer_size, size=gates_in_layer)
    offset_for_b = rng.integers(1, previous_layer_size, size=gates_in_layer)
    input_b = (input_a + offset_for_b) % previous_layer_size
    return input_a.astype(np.int64), input_b.astype(np.int64)


class RelaxedLogicGateNetwork(torch.nn.Module):
    def __init__(self, wiring_a_per_layer, wiring_b_per_layer):
        super().__init__()
        self.wiring_a_per_layer = [torch.from_numpy(array) for array in wiring_a_per_layer]
        self.wiring_b_per_layer = [torch.from_numpy(array) for array in wiring_b_per_layer]
        self.function_logits = torch.nn.ParameterList(
            torch.nn.Parameter(torch.randn(gates, 16)) for gates in GATES_PER_LAYER
        )

    def forward(self, input_bits: torch.Tensor) -> torch.Tensor:
        previous_layer_output = input_bits
        for layer_index in range(len(GATES_PER_LAYER)):
            input_a = previous_layer_output[:, self.wiring_a_per_layer[layer_index]]
            input_b = previous_layer_output[:, self.wiring_b_per_layer[layer_index]]
            weights = torch.softmax(self.function_logits[layer_index], dim=1)
            relaxed_values = relaxed_gate_functions(input_a, input_b)
            previous_layer_output = (relaxed_values * weights[None]).sum(dim=-1)
        group_sums = previous_layer_output.reshape(len(input_bits), NUMBER_OF_CLASSES, -1).sum(dim=2)
        return group_sums / TAU


def train(model: RelaxedLogicGateNetwork, train_bits: torch.Tensor, train_labels: torch.Tensor, generator):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    number_of_images = train_bits.shape[0]
    for epoch_index in range(EPOCHS):
        permutation = torch.randperm(number_of_images, generator=generator)
        total_loss = 0.0
        for start in range(0, number_of_images, BATCH_SIZE):
            batch = permutation[start : start + BATCH_SIZE]
            loss = F.cross_entropy(model(train_bits[batch]), train_labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        print(f"  epoch {epoch_index + 1}/{EPOCHS}: mean relaxed loss {total_loss / number_of_images:.4f}", flush=True)


def discretized_gate_functions_and_global_wiring(model: RelaxedLogicGateNetwork):
    """Argmax function per gate, and global signal indices (inputs 0..767, then gate outputs in order)."""
    function_indices, input_a_global, input_b_global = [], [], []
    previous_layer_first_signal_index = 0
    current_layer_first_signal_index = INPUT_SIGNAL_COUNT
    for layer_index in range(len(GATES_PER_LAYER)):
        function_indices.append(torch.argmax(model.function_logits[layer_index], dim=1).numpy())
        input_a_global.append(model.wiring_a_per_layer[layer_index].numpy() + previous_layer_first_signal_index)
        input_b_global.append(model.wiring_b_per_layer[layer_index].numpy() + previous_layer_first_signal_index)
        previous_layer_first_signal_index = current_layer_first_signal_index
        current_layer_first_signal_index += GATES_PER_LAYER[layer_index]
    return (
        np.concatenate(function_indices).astype(np.uint8),
        np.concatenate(input_a_global).astype(np.int64),
        np.concatenate(input_b_global).astype(np.int64),
    )


def encode_gate_records(function_indices: np.ndarray, input_a: np.ndarray, input_b: np.ndarray) -> bytes:
    records = bytearray()
    for gate_index in range(len(function_indices)):
        records.append(int(function_indices[gate_index]))
        records += int(input_a[gate_index]).to_bytes(2, "little")
        records += int(input_b[gate_index]).to_bytes(2, "little")
    if len(records) != len(function_indices) * GATE_RECORD_BYTES:
        raise ValueError("gate record length mismatch")
    return bytes(records)


def write_golden_vectors(function_indices, input_a, input_b, test_pixels, test_labels) -> dict:
    golden_directory = MODEL_DIRECTORY / "golden"
    golden_directory.mkdir(parents=True, exist_ok=True)
    golden_pixels = test_pixels[:NUMBER_OF_GOLDEN_CASES]
    input_bytes = binarize_pixels_to_thermometer_bytes(golden_pixels)
    output_bytes = evaluate_gate_network_on_signal_bytes(function_indices, input_a, input_b, GATES_PER_LAYER, input_bytes)
    # Each class group has GATES_PER_LAYER[-1] / 10 outputs, so counts can exceed 255: store them as uint16.
    class_counts = class_true_counts_from_output_bytes(output_bytes, NUMBER_OF_CLASSES)
    class_counts_uint16_little_endian = class_counts.astype("<u2")
    files = {
        "inputs_pixels_uint8_100x256.bin": golden_pixels.tobytes(),
        "class_true_counts_uint16_le_100x10.bin": class_counts_uint16_little_endian.tobytes(),
    }
    for file_name, file_bytes in files.items():
        (golden_directory / file_name).write_bytes(file_bytes)
    manifest = {
        "format_version": 1,
        "model_name": MODEL_NAME,
        "number_of_cases": NUMBER_OF_GOLDEN_CASES,
        "produced_by": "reference/logic_gate_network_reference.py via train/train_mnist_logic_gate_network.py",
        "source_split": "mnist16 test images 0..99",
        "labels": test_labels[:NUMBER_OF_GOLDEN_CASES].tolist(),
        "predicted_classes": predict_class_first_maximum_wins(class_counts).tolist(),
        "files": {
            file_name: {"sha256": hashlib.sha256(file_bytes).hexdigest(), "bytes": len(file_bytes)}
            for file_name, file_bytes in files.items()
        },
    }
    (golden_directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    torch.manual_seed(RANDOM_SEED)
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    rng = np.random.default_rng(RANDOM_SEED)
    train_pixels, train_labels = load_mnist16_split("train")
    test_pixels, test_labels = load_mnist16_split("test")
    train_bits = torch.from_numpy((binarize_pixels_to_thermometer_bytes(train_pixels) == 0xFF).astype(np.float32))

    wiring_a, wiring_b = [], []
    previous_layer_size = INPUT_SIGNAL_COUNT
    for gates_in_layer in GATES_PER_LAYER:
        input_a, input_b = make_random_layer_wiring(previous_layer_size, gates_in_layer, rng)
        wiring_a.append(input_a)
        wiring_b.append(input_b)
        previous_layer_size = gates_in_layer
    model = RelaxedLogicGateNetwork(wiring_a, wiring_b)

    print(f"relaxed training: gates per layer {GATES_PER_LAYER}, {EPOCHS} epochs", flush=True)
    train(model, train_bits, torch.from_numpy(train_labels), generator)

    function_indices, input_a_global, input_b_global = discretized_gate_functions_and_global_wiring(model)
    test_output_bytes = evaluate_gate_network_on_signal_bytes(
        function_indices, input_a_global, input_b_global, GATES_PER_LAYER,
        binarize_pixels_to_thermometer_bytes(test_pixels),
    )
    test_counts = class_true_counts_from_output_bytes(test_output_bytes, NUMBER_OF_CLASSES)
    discrete_test_accuracy = 100.0 * float(np.mean(predict_class_first_maximum_wins(test_counts) == test_labels))
    print(f"discretized integer reference test accuracy: {discrete_test_accuracy:.2f}%", flush=True)

    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    gate_bytes = encode_gate_records(function_indices, input_a_global, input_b_global)
    (MODEL_DIRECTORY / f"{MODEL_NAME}.gates.bin").write_bytes(gate_bytes)
    golden_manifest = write_golden_vectors(function_indices, input_a_global, input_b_global, test_pixels, test_labels)
    summary = {
        "model_name": MODEL_NAME,
        "gates_per_layer": list(GATES_PER_LAYER),
        "input_signal_count": INPUT_SIGNAL_COUNT,
        "thermometer_thresholds": list(THERMOMETER_THRESHOLDS),
        "number_of_classes": NUMBER_OF_CLASSES,
        "output_group_size": GATES_PER_LAYER[-1] // NUMBER_OF_CLASSES,
        "tau": TAU,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "random_seed": RANDOM_SEED,
        "gate_function_names": list(GATE_FUNCTION_NAMES),
        "gate_record_bytes": GATE_RECORD_BYTES,
        "gate_record_format": "[function_index uint8, input_a uint16 LE, input_b uint16 LE]",
        "discretized_integer_test_accuracy_percent": discrete_test_accuracy,
        "gate_bin_sha256": hashlib.sha256(gate_bytes).hexdigest(),
        "golden_cases": golden_manifest["number_of_cases"],
    }
    (MODEL_DIRECTORY / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

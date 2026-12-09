"""Train, quantize and export the INT8 MNIST MLP 256-64-64-10 (manual P2-T02). Host only.

Pipeline:
  1. Float pretraining (no quantization), mild augmentation: per-batch random 1-pixel shift.
  2. Calibration: hidden activation scale = 99.9th percentile of the float hidden ReLU output / 255.
  3. Quantization-aware training (QAT): weights fake-quantized to int8 with one symmetric scale per layer,
     hidden activations fake-quantized to uint8 with the calibrated scale; straight-through estimator.
  4. Export: int8 weights, requantization multiplier and shift per hidden layer, ECLIPSE IR, golden vectors
     produced ONLY by reference/int8_mlp_reference.py.

Run from the repository root:  .venv/bin/python train/train_mnist_int8_mlp_qat.py
Outputs: models/mnist_int8_mlp/ (committed, small), build/mnist_int8_mlp_qat.pt (checkpoint, gitignored).
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))

import itertools

from reference.fnv1a_32 import fnv1a_32
from reference.int8_mlp_reference import (
    run_int8_dense_layer_with_requantization,
    run_int8_final_dense_layer_accumulators,
)
from reference.validate_eclipse_ir import validate_eclipse_ir

LAYER_SIZES = (256, 64, 64, 10)
PIXELS_PER_IMAGE = 256
IMAGE_SIDE_PIXELS = 16
PRETRAIN_EPOCHS = 30
QAT_EPOCHS = 10
PRETRAIN_LEARNING_RATE = 1e-3
QAT_LEARNING_RATE = 3e-4
BATCH_SIZE = 128
RANDOM_SEED = 0
HIDDEN_ACTIVATION_CALIBRATION_QUANTILE = 0.999
NUMBER_OF_GOLDEN_CASES = 100
MODEL_NAME = "mnist_int8_mlp"
DATASET_DIRECTORY = REPOSITORY_ROOT / "datasets" / "mnist16"
MODEL_DIRECTORY = REPOSITORY_ROOT / "models" / MODEL_NAME
CHECKPOINT_PATH = REPOSITORY_ROOT / "build" / f"{MODEL_NAME}_qat.pt"


def load_mnist16_split(split_name: str) -> tuple[np.ndarray, np.ndarray]:
    images = np.load(DATASET_DIRECTORY / f"{split_name}_images.npy")
    labels = np.load(DATASET_DIRECTORY / f"{split_name}_labels.npy")
    if images.dtype != np.uint8 or images.shape[1:] != (IMAGE_SIDE_PIXELS, IMAGE_SIDE_PIXELS):
        raise ValueError(f"{split_name} images must be uint8 [N,16,16], got {images.dtype} {images.shape}")
    return images.reshape(len(images), PIXELS_PER_IMAGE), labels.astype(np.int64)


class DenseMlpWithoutBiases(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense_layers = nn.ModuleList(
            nn.Linear(input_size, output_size, bias=False)
            for input_size, output_size in itertools.pairwise(LAYER_SIZES)
        )

    def forward_float(self, pixels_0_to_1: torch.Tensor) -> torch.Tensor:
        activation = pixels_0_to_1
        last_index = len(self.dense_layers) - 1
        for layer_index, dense_layer in enumerate(self.dense_layers):
            activation = dense_layer(activation)
            if layer_index < last_index:
                activation = F.relu(activation)
        return activation

    def forward_qat(self, pixels_0_to_1: torch.Tensor, hidden_activation_scales: list[float]) -> torch.Tensor:
        activation = pixels_0_to_1
        last_index = len(self.dense_layers) - 1
        for layer_index, dense_layer in enumerate(self.dense_layers):
            activation = activation @ fake_quantize_weights_int8_per_layer(dense_layer.weight).T
            if layer_index < last_index:
                activation = F.relu(activation)
                activation = fake_quantize_activation_uint8(activation, hidden_activation_scales[layer_index])
        return activation


def fake_quantize_weights_int8_per_layer(weight: torch.Tensor) -> torch.Tensor:
    weight_scale = weight.detach().abs().max() / 127.0
    if weight_scale.item() == 0.0:
        raise ValueError("all-zero weight tensor cannot be quantized")
    quantized_codes = torch.clamp(torch.round(weight / weight_scale), -127, 127)
    return weight + (quantized_codes * weight_scale - weight).detach()


def fake_quantize_activation_uint8(activation: torch.Tensor, activation_scale: float) -> torch.Tensor:
    quantized_codes = torch.clamp(torch.round(activation / activation_scale), 0, 255)
    return activation + (quantized_codes * activation_scale - activation).detach()


def random_one_pixel_shift_augmentation(pixels_uint8_float: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    images = pixels_uint8_float.view(-1, 1, IMAGE_SIDE_PIXELS, IMAGE_SIDE_PIXELS)
    padded = F.pad(images, (1, 1, 1, 1))
    shift_rows, shift_columns = torch.randint(0, 3, (2,), generator=generator).tolist()
    shifted = padded[:, :, shift_rows : shift_rows + IMAGE_SIDE_PIXELS, shift_columns : shift_columns + IMAGE_SIDE_PIXELS]
    return shifted.reshape(-1, PIXELS_PER_IMAGE)


def train_for_epochs(model, forward_function, train_pixels, train_labels, epochs, learning_rate, generator):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    number_of_training_images = train_pixels.shape[0]
    for epoch_index in range(epochs):
        permutation = torch.randperm(number_of_training_images, generator=generator)
        total_loss = 0.0
        for batch_start in range(0, number_of_training_images, BATCH_SIZE):
            batch_indices = permutation[batch_start : batch_start + BATCH_SIZE]
            batch_pixels = random_one_pixel_shift_augmentation(train_pixels[batch_indices], generator)
            logits = forward_function(batch_pixels / 255.0)
            loss = F.cross_entropy(logits, train_labels[batch_indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_indices)
        print(f"  epoch {epoch_index + 1}/{epochs}: mean training loss {total_loss / number_of_training_images:.4f}")


def float_accuracy_percent(model, test_pixels: torch.Tensor, test_labels: torch.Tensor) -> float:
    with torch.no_grad():
        predicted_labels = model.forward_float(test_pixels / 255.0).argmax(dim=1)
    return 100.0 * (predicted_labels == test_labels).float().mean().item()


def calibrate_hidden_activation_scales(model, train_pixels: torch.Tensor) -> list[float]:
    activation_scales = []
    activation = train_pixels / 255.0
    with torch.no_grad():
        last_index = len(model.dense_layers) - 1
        for layer_index, dense_layer in enumerate(model.dense_layers[:-1]):
            activation = F.relu(dense_layer(activation))
            high_percentile_value = torch.quantile(activation.flatten(), HIDDEN_ACTIVATION_CALIBRATION_QUANTILE).item()
            if high_percentile_value <= 0.0:
                raise ValueError(f"hidden layer {layer_index} is never positive; cannot calibrate its scale")
            activation_scales.append(high_percentile_value / 255.0)
        assert len(activation_scales) == last_index
    return activation_scales


def choose_requantization_multiplier_and_shift(real_ratio: float) -> tuple[int, int]:
    """Largest shift whose multiplier stays within 1..255, so the multiplier keeps the most precision."""
    if not real_ratio > 0.0:
        raise ValueError(f"requantization ratio must be positive, got {real_ratio}")
    for shift_bits in range(31, 0, -1):
        multiplier = round(real_ratio * (1 << shift_bits))
        if 1 <= multiplier <= 255:
            approximation_error_fraction = abs(multiplier / (1 << shift_bits) - real_ratio) / real_ratio
            if approximation_error_fraction > 0.01:
                raise ValueError(f"requantization approximation error {approximation_error_fraction:.4%} above 1%")
            return multiplier, shift_bits
    raise ValueError(f"no multiplier/shift represents ratio {real_ratio}")


def quantize_weight_matrix_to_int8(weight_matrix: np.ndarray) -> tuple[np.ndarray, float]:
    weight_scale = float(np.abs(weight_matrix).max()) / 127.0
    codes = np.clip(np.round(weight_matrix / weight_scale), -127, 127).astype(np.int8)
    return codes, weight_scale


def build_integer_model_from_trained_weights(model, hidden_activation_scales: list[float]) -> list[dict]:
    """Returns one record per dense layer with int8 weights and, for hidden layers, requantization parameters."""
    layer_records = []
    input_activation_scale = 1.0 / 255.0
    for layer_index, dense_layer in enumerate(model.dense_layers):
        weight_codes, weight_scale = quantize_weight_matrix_to_int8(dense_layer.weight.detach().numpy())
        record = {"weights": weight_codes, "weight_scale_real": weight_scale}
        is_last_layer = layer_index == len(model.dense_layers) - 1
        if not is_last_layer:
            output_activation_scale = hidden_activation_scales[layer_index]
            real_ratio = weight_scale * input_activation_scale / output_activation_scale
            multiplier, shift_bits = choose_requantization_multiplier_and_shift(real_ratio)
            record["requantization"] = {
                "multiplier_uint8": multiplier,
                "shift_bits": shift_bits,
                "apply_relu": True,
                "real_ratio_host_only": real_ratio,
            }
            input_activation_scale = output_activation_scale
        layer_records.append(record)
    return layer_records


def run_integer_reference_on_one_image(pixels_uint8: np.ndarray, layer_records: list[dict]):
    hidden_activations = []
    activation = pixels_uint8
    for record in layer_records[:-1]:
        requantization = record["requantization"]
        activation = run_int8_dense_layer_with_requantization(
            activation,
            record["weights"],
            requantization["multiplier_uint8"],
            requantization["shift_bits"],
            requantization["apply_relu"],
        )
        hidden_activations.append(activation)
    logit_accumulators = run_int8_final_dense_layer_accumulators(activation, layer_records[-1]["weights"])
    return hidden_activations, logit_accumulators


def integer_accuracy_percent_and_predictions(layer_records, test_pixels_uint8, test_labels):
    predicted_labels = np.empty(len(test_labels), dtype=np.int64)
    for image_index in range(len(test_labels)):
        _, logits = run_integer_reference_on_one_image(test_pixels_uint8[image_index], layer_records)
        predicted_labels[image_index] = int(np.argmax(logits))
    accuracy = 100.0 * float(np.mean(predicted_labels == test_labels))
    return accuracy, predicted_labels



def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_eclipse_ir_files(layer_records: list[dict]) -> None:
    blob_parts = []
    blob_length_bytes = 0
    layers_metadata = []
    input_shape_so_far = [PIXELS_PER_IMAGE]
    for layer_index, record in enumerate(layer_records):
        weight_codes = record["weights"]
        output_features, input_features = weight_codes.shape
        weight_bytes = weight_codes.tobytes()
        padding_bytes = (-blob_length_bytes) % 4
        blob_parts.append(b"\x00" * padding_bytes)
        blob_length_bytes += padding_bytes
        weight_offset = blob_length_bytes
        blob_parts.append(weight_bytes)
        blob_length_bytes += len(weight_bytes)
        layer_metadata = {
            "layer_name": f"dense_{layer_index + 1}",
            "layer_type": "dense_int8",
            "input_shape": input_shape_so_far,
            "output_shape": [output_features],
            "weight_format": "int8_per_layer_symmetric",
            "tensors": [
                {
                    "tensor_name": "weights",
                    "dtype": "int8",
                    "shape": [output_features, input_features],
                    "blob_offset_bytes": weight_offset,
                    "blob_length_bytes": len(weight_bytes),
                    "fixed_point_fractional_bits": 0,
                }
            ],
            "weight_scale_real_host_only": record["weight_scale_real"],
        }
        if "requantization" in record:
            layer_metadata["requantization"] = {
                key: value
                for key, value in record["requantization"].items()
                if key != "real_ratio_host_only"
            }
            layer_metadata["real_requantization_ratio_host_only"] = record["requantization"]["real_ratio_host_only"]
        layers_metadata.append(layer_metadata)
        input_shape_so_far = [output_features]
    model_metadata = {"format_version": 1, "model_name": MODEL_NAME, "layers": layers_metadata}
    blob = b"".join(blob_parts)
    validate_eclipse_ir(model_metadata, len(blob))
    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    (MODEL_DIRECTORY / f"{MODEL_NAME}.eclipse.json").write_text(json.dumps(model_metadata, indent=2) + "\n")
    (MODEL_DIRECTORY / f"{MODEL_NAME}.eclipse.bin").write_bytes(blob)


def write_golden_vectors(layer_records: list[dict], test_pixels_uint8, test_labels) -> dict:
    golden_directory = MODEL_DIRECTORY / "golden"
    golden_directory.mkdir(parents=True, exist_ok=True)
    golden_inputs = test_pixels_uint8[:NUMBER_OF_GOLDEN_CASES].astype(np.uint8)
    hidden_1_outputs, hidden_2_outputs, logit_outputs = [], [], []
    for image_index in range(NUMBER_OF_GOLDEN_CASES):
        hidden_activations, logits = run_integer_reference_on_one_image(golden_inputs[image_index], layer_records)
        hidden_1_outputs.append(hidden_activations[0])
        hidden_2_outputs.append(hidden_activations[1])
        logit_outputs.append(logits.astype("<i4"))
    hidden_1_array = np.stack(hidden_1_outputs).astype(np.uint8)
    hidden_2_array = np.stack(hidden_2_outputs).astype(np.uint8)
    logit_array = np.stack(logit_outputs).astype("<i4")
    files = {
        "inputs_uint8_100x256.bin": golden_inputs.tobytes(),
        "hidden_1_uint8_100x64.bin": hidden_1_array.tobytes(),
        "hidden_2_uint8_100x64.bin": hidden_2_array.tobytes(),
        "logits_int32_100x10.bin": logit_array.tobytes(),
    }
    for file_name, file_bytes in files.items():
        (golden_directory / file_name).write_bytes(file_bytes)
    manifest = {
        "format_version": 1,
        "model_name": MODEL_NAME,
        "number_of_cases": NUMBER_OF_GOLDEN_CASES,
        "produced_by": "reference/int8_mlp_reference.py via train/train_mnist_int8_mlp_qat.py",
        "source_split": "mnist16 test images 0..99",
        "labels": test_labels[:NUMBER_OF_GOLDEN_CASES].tolist(),
        "predicted_classes": [int(np.argmax(row)) for row in logit_array],
        "logits_output_fnv1a32_per_case": [fnv1a_32(row.tobytes()) for row in logit_array],
        "files": {
            file_name: {"sha256": sha256_hex(file_bytes), "bytes": len(file_bytes)}
            for file_name, file_bytes in files.items()
        },
    }
    (golden_directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    torch.manual_seed(RANDOM_SEED)
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    train_pixels_numpy, train_labels_numpy = load_mnist16_split("train")
    test_pixels_numpy, test_labels_numpy = load_mnist16_split("test")
    train_pixels = torch.from_numpy(train_pixels_numpy).float()
    train_labels = torch.from_numpy(train_labels_numpy)
    test_pixels = torch.from_numpy(test_pixels_numpy).float()
    test_labels = torch.from_numpy(test_labels_numpy)

    model = DenseMlpWithoutBiases()
    print(f"float pretraining for {PRETRAIN_EPOCHS} epochs")
    train_for_epochs(model, model.forward_float, train_pixels, train_labels,
                     PRETRAIN_EPOCHS, PRETRAIN_LEARNING_RATE, generator)
    float_accuracy_before_qat = float_accuracy_percent(model, test_pixels, test_labels)
    print(f"float test accuracy (no quantization): {float_accuracy_before_qat:.2f}%")

    hidden_activation_scales = calibrate_hidden_activation_scales(model, train_pixels)
    print(f"calibrated hidden activation scales (real units per uint8 step): {hidden_activation_scales}")

    print(f"quantization-aware training for {QAT_EPOCHS} epochs")
    train_for_epochs(model, lambda pixels: model.forward_qat(pixels, hidden_activation_scales),
                     train_pixels, train_labels, QAT_EPOCHS, QAT_LEARNING_RATE, generator)
    with torch.no_grad():
        qat_fake_quantized_accuracy = 100.0 * (
            model.forward_qat(test_pixels / 255.0, hidden_activation_scales).argmax(dim=1) == test_labels
        ).float().mean().item()
    print(f"fake-quantized test accuracy after QAT: {qat_fake_quantized_accuracy:.2f}%")

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "hidden_activation_scales": hidden_activation_scales},
               CHECKPOINT_PATH)

    layer_records = build_integer_model_from_trained_weights(model, hidden_activation_scales)
    integer_accuracy, _ = integer_accuracy_percent_and_predictions(layer_records, test_pixels_numpy, test_labels_numpy)
    print(f"integer reference test accuracy: {integer_accuracy:.2f}%")

    write_eclipse_ir_files(layer_records)
    golden_manifest = write_golden_vectors(layer_records, test_pixels_numpy, test_labels_numpy)
    summary = {
        "model_name": MODEL_NAME,
        "layer_sizes": list(LAYER_SIZES),
        "random_seed": RANDOM_SEED,
        "pretrain_epochs": PRETRAIN_EPOCHS,
        "qat_epochs": QAT_EPOCHS,
        "float_test_accuracy_percent_before_qat": float_accuracy_before_qat,
        "fake_quantized_test_accuracy_percent_after_qat": qat_fake_quantized_accuracy,
        "integer_reference_test_accuracy_percent": integer_accuracy,
        "integer_minus_float_accuracy_points": integer_accuracy - float_accuracy_before_qat,
        "hidden_activation_scales_real_per_uint8_step": hidden_activation_scales,
        "requantization": [record.get("requantization", {}) for record in layer_records],
        "golden_cases": golden_manifest["number_of_cases"],
        "artifact_sha256": {
            file_name: sha256_hex((MODEL_DIRECTORY / file_name).read_bytes())
            for file_name in [f"{MODEL_NAME}.eclipse.json", f"{MODEL_NAME}.eclipse.bin"]
        },
    }
    (MODEL_DIRECTORY / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

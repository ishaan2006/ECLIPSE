"""E007 low-bit rows: INT8 control, INT4, ternary (group 128) and binary weights for the MNIST 16x16 MLP (host only).

Same protocol as train/train_mnist_int8_mlp_qat.py: the same float pretraining (same seeds, same random-number order,
so the float model is identical), the same calibrated uint8 hidden-activation scales, and the same QAT budget and
learning rate. Only the weight quantizer differs. The INT8 row is run again here as a control.

Accuracy is the host fake-quant forward (float arithmetic on quantized values), NOT an integer reference: the
per-group scales of the ternary format are not integer-exact yet. The ternary LUT row checks the integer codes of
layer 1 with reference/ternary_lut_subset_sum_reference.py on every test image (bit-exact check).

Run from the repository root:  .venv/bin/python -m train.train_mnist_low_bit_formats
Output: experiments/E007_format_shootout/raw/low_bit_rows.json (checkpoint of the float model: build/E007/).
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from reference.ternary_lut_subset_sum_reference import (
    encode_ternary_codes_as_plus_and_minus_masks,
    run_ternary_dense_layer_direct_integer_dot_product,
    run_ternary_dense_layer_with_subset_sum_lookup_tables,
)
from train.train_mnist_int8_mlp_qat import (
    PRETRAIN_EPOCHS,
    PRETRAIN_LEARNING_RATE,
    QAT_EPOCHS,
    QAT_LEARNING_RATE,
    RANDOM_SEED,
    DenseMlpWithoutBiases,
    calibrate_hidden_activation_scales,
    fake_quantize_activation_uint8,
    fake_quantize_weights_int8_per_layer,
    float_accuracy_percent,
    load_mnist16_split,
    train_for_epochs,
)

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
FLOAT_CHECKPOINT_PATH = REPOSITORY_ROOT / "build" / "E007" / "float_pretrained_mnist_mlp.pt"
RESULTS_PATH = REPOSITORY_ROOT / "experiments" / "E007_format_shootout" / "raw" / "low_bit_rows.json"
TERNARY_GROUP_SIZE_INPUTS = 128
LUT_GROUP_SIZE_INPUTS = 4
INT4_MAXIMUM_CODE = 7
WEIGHTS_PER_MODEL = 256 * 64 + 64 * 64 + 64 * 10


def quantize_weight_int4_per_layer(weight: torch.Tensor) -> torch.Tensor:
    weight_scale = weight.detach().abs().max() / INT4_MAXIMUM_CODE
    if weight_scale.item() == 0.0:
        raise ValueError("all-zero weight tensor cannot be quantized")
    codes = torch.clamp(torch.round(weight / weight_scale), -INT4_MAXIMUM_CODE, INT4_MAXIMUM_CODE)
    return weight + (codes * weight_scale - weight).detach()


def ternary_codes_and_scales_grouped(weight: torch.Tensor, group_size_inputs: int):
    """Codes in {-1, 0, +1} and one scale (mean |w|) per group of inputs, per output row."""
    number_of_outputs, number_of_inputs = weight.shape
    group = min(group_size_inputs, number_of_inputs)
    if number_of_inputs % group:
        raise ValueError(f"{number_of_inputs} inputs is not a multiple of the group size {group}")
    grouped = weight.detach().reshape(number_of_outputs, number_of_inputs // group, group)
    scales = grouped.abs().mean(dim=2, keepdim=True)
    if (scales == 0).any():
        raise ValueError("a weight group is all zero; cannot compute its scale")
    codes = torch.clamp(torch.round(grouped / scales), -1, 1)
    return codes, scales


def quantize_weight_ternary_grouped(weight: torch.Tensor) -> torch.Tensor:
    codes, scales = ternary_codes_and_scales_grouped(weight, TERNARY_GROUP_SIZE_INPUTS)
    quantized = (codes * scales).reshape(weight.shape)
    return weight + (quantized - weight).detach()


def quantize_weight_binary_per_row(weight: torch.Tensor) -> torch.Tensor:
    row_scales = weight.detach().abs().mean(dim=1, keepdim=True)
    if (row_scales == 0).any():
        raise ValueError("a weight row is all zero; cannot compute its scale")
    signs = torch.where(weight.detach() >= 0, torch.ones_like(weight), -torch.ones_like(weight))
    return weight + (signs * row_scales - weight).detach()


FORMATS = {
    "int8_per_layer_control": (fake_quantize_weights_int8_per_layer, 8),
    "int4_per_layer": (quantize_weight_int4_per_layer, 4),
    "ternary_group128": (quantize_weight_ternary_grouped, 2),
    "binary_per_row": (quantize_weight_binary_per_row, 1),
}


def forward_fake_quant(model, pixels_0_to_1: torch.Tensor, hidden_activation_scales, quantize_weight) -> torch.Tensor:
    activation = pixels_0_to_1
    last_index = len(model.dense_layers) - 1
    for layer_index, dense_layer in enumerate(model.dense_layers):
        activation = activation @ quantize_weight(dense_layer.weight).T
        if layer_index < last_index:
            activation = F.relu(activation)
            activation = fake_quantize_activation_uint8(activation, hidden_activation_scales[layer_index])
    return activation


def test_accuracy_percent(model, quantize_weight, hidden_activation_scales, test_pixels, test_labels) -> float:
    with torch.no_grad():
        predicted = forward_fake_quant(model, test_pixels / 255.0, hidden_activation_scales, quantize_weight).argmax(dim=1)
    return 100.0 * (predicted == test_labels).float().mean().item()


def ternary_lut_layer_one_exactness_mismatches(model, test_pixels_uint8: np.ndarray) -> int:
    """Layer-1 integer codes against the subset-sum LUT, every test image. Returns the number of mismatching images."""
    codes, _ = ternary_codes_and_scales_grouped(model.dense_layers[0].weight, TERNARY_GROUP_SIZE_INPUTS)
    codes_out_by_in = codes.reshape(model.dense_layers[0].weight.shape).numpy().astype(np.int64)
    plus_masks, minus_masks = encode_ternary_codes_as_plus_and_minus_masks(codes_out_by_in, LUT_GROUP_SIZE_INPUTS)
    mismatching_images = 0
    for image_pixels in test_pixels_uint8:
        lut_accumulators = run_ternary_dense_layer_with_subset_sum_lookup_tables(image_pixels, plus_masks, minus_masks,
                                                                                 LUT_GROUP_SIZE_INPUTS)
        direct_accumulators = run_ternary_dense_layer_direct_integer_dot_product(image_pixels, codes_out_by_in)
        if not np.array_equal(lut_accumulators, direct_accumulators):
            mismatching_images += 1
    return mismatching_images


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
    print(f"float pretraining for {PRETRAIN_EPOCHS} epochs (same order as the INT8 script)")
    train_for_epochs(model, model.forward_float, train_pixels, train_labels,
                     PRETRAIN_EPOCHS, PRETRAIN_LEARNING_RATE, generator)
    float_accuracy = float_accuracy_percent(model, test_pixels, test_labels)
    print(f"float test accuracy: {float_accuracy:.2f}% (INT8 script: 97.48%)")
    hidden_activation_scales = calibrate_hidden_activation_scales(model, train_pixels)
    FLOAT_CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), FLOAT_CHECKPOINT_PATH)
    float_state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    generator_state_after_pretraining = generator.get_state()

    rows = {}
    for format_name, (quantize_weight, bits_per_weight) in FORMATS.items():
        model.load_state_dict(float_state)
        generator.set_state(generator_state_after_pretraining)
        print(f"QAT for {QAT_EPOCHS} epochs, format {format_name}")
        train_for_epochs(model, lambda pixels, q=quantize_weight: forward_fake_quant(model, pixels, hidden_activation_scales, q),
                         train_pixels, train_labels, QAT_EPOCHS, QAT_LEARNING_RATE, generator)
        accuracy = test_accuracy_percent(model, quantize_weight, hidden_activation_scales, test_pixels, test_labels)
        rows[format_name] = {
            "test_accuracy_percent_host_fake_quant": accuracy,
            "bits_per_weight": bits_per_weight,
            "weight_bytes_exact": WEIGHTS_PER_MODEL * bits_per_weight // 8,
        }
        print(f"  {format_name}: test accuracy {accuracy:.2f}%, weight bytes {rows[format_name]['weight_bytes_exact']}")
        if format_name == "ternary_group128":
            mismatches = ternary_lut_layer_one_exactness_mismatches(model, test_pixels_numpy)
            rows["ternary_lut_subset_sum"] = {
                "test_images_checked": int(test_pixels_numpy.shape[0]),
                "layer_one_mismatching_images_vs_direct_dot_product": mismatches,
                "lut_group_size_inputs": LUT_GROUP_SIZE_INPUTS,
                "weight_bytes_exact": WEIGHTS_PER_MODEL * 2 // 8,
            }
            print(f"  ternary LUT: mismatching images vs direct integer dot product = {mismatches}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps({"float_accuracy_percent": float_accuracy, "rows": rows}, indent=2) + "\n")
    print(f"wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()

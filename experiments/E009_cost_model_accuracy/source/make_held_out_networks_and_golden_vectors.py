"""E009: build five held-out 256-input dense INT8 networks, compile each with compiler/eclipse_compile.py, and write their
golden logits from the host integer reference on the same 1000 MNIST test images used by MLPINF (build/P2-T04).

Random int8 weights (fixed seed per network). Hidden requantization is calibrated on the first 250 images so that the 99th
percentile of positive accumulators maps near 255: shift = floor(log2(p99)), multiplier = round(255 * 2**shift / p99).
Output per network (build/E009/<network>/): <network>.eclipse.json/.bin, eclipse_model_layers.h, ECLWGT.8xv, MLPGOU.8xv,
manifest.json. The test images, labels and the MNIST weights are NOT copied: the runner reads them from build/P2-T04.
"""

import json
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT))

from compiler.eclipse_compile import compile_model_to_calculator_build
from reference.int8_mlp_reference import compute_int8_dense_accumulators, run_int8_dense_layer_with_requantization
from reference.validate_eclipse_ir import load_validated_eclipse_ir
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

TEST_VECTOR_DIRECTORY = REPOSITORY_ROOT / "build/P2-T04"
OUTPUT_ROOT = REPOSITORY_ROOT / "build/E009"
INPUT_FEATURES = 256
OUTPUT_CLASSES = 10
NUMBER_OF_IMAGES = 1000
NUMBER_OF_CALIBRATION_IMAGES = 250
HELD_OUT_LAYER_WIDTHS = {
    "h1_256_16_10": [16],
    "h2_256_32_10": [32],
    "h3_256_40_40_10": [40, 40],
    "h4_256_48_24_10": [48, 24],
    "h5_256_64_32_10": [64, 32],
}


def load_test_images_uint8() -> np.ndarray:
    images = [np.frombuffer((TEST_VECTOR_DIRECTORY / f"MLPI{index}.bin").read_bytes(), dtype=np.uint8)
              for index in range(1, 5)]
    stacked = np.concatenate(images).reshape(NUMBER_OF_IMAGES, INPUT_FEATURES)
    return stacked


def calibrate_requantization(accumulators_positive_p99: float) -> tuple[int, int]:
    if accumulators_positive_p99 < 1:
        raise ValueError(f"calibration accumulator p99 {accumulators_positive_p99} is too small")
    shift_bits = int(np.floor(np.log2(accumulators_positive_p99)))
    multiplier = round(255 * 2**shift_bits / accumulators_positive_p99)
    if not 1 <= multiplier <= 255 or shift_bits < 1:
        raise ValueError(f"requantization out of range: multiplier {multiplier}, shift {shift_bits}")
    return multiplier, shift_bits


def make_network(network_name: str, hidden_widths: list[int], images: np.ndarray, seed: int) -> dict:
    generator = np.random.default_rng(seed)
    widths = [INPUT_FEATURES] + hidden_widths + [OUTPUT_CLASSES]
    weights = [generator.integers(-127, 128, size=(widths[i + 1], widths[i]), dtype=np.int8)
               for i in range(len(widths) - 1)]

    calibration_activations = images[:NUMBER_OF_CALIBRATION_IMAGES]
    requantization_per_hidden_layer = []
    for layer_index in range(len(hidden_widths)):
        accumulators = np.stack([compute_int8_dense_accumulators(activation, weights[layer_index])
                                 for activation in calibration_activations])
        positive_p99 = float(np.percentile(accumulators[accumulators > 0], 99))
        multiplier, shift_bits = calibrate_requantization(positive_p99)
        requantization_per_hidden_layer.append((multiplier, shift_bits))
        calibration_activations = np.stack([
            run_int8_dense_layer_with_requantization(activation, weights[layer_index], multiplier, shift_bits, True)
            for activation in calibration_activations])

    golden_logits = np.zeros((NUMBER_OF_IMAGES, OUTPUT_CLASSES), dtype=np.int64)
    for image_index in range(NUMBER_OF_IMAGES):
        activation = images[image_index]
        for layer_index in range(len(hidden_widths)):
            multiplier, shift_bits = requantization_per_hidden_layer[layer_index]
            activation = run_int8_dense_layer_with_requantization(activation, weights[layer_index], multiplier,
                                                                  shift_bits, True)
        golden_logits[image_index] = compute_int8_dense_accumulators(activation, weights[-1])
    if np.abs(golden_logits).max() >= 2**31:
        raise OverflowError("golden logits do not fit int32")

    output_directory = OUTPUT_ROOT / network_name
    output_directory.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    layers = []
    for layer_index, layer_weights in enumerate(weights):
        out_features, in_features = layer_weights.shape
        offset = len(blob)
        blob.extend(layer_weights.tobytes())
        blob.extend(b"\x00" * ((-len(blob)) % 4))
        layer = {
            "layer_name": f"dense_{layer_index + 1}",
            "layer_type": "dense_int8",
            "input_shape": [in_features],
            "output_shape": [out_features],
            "weight_format": "int8_per_layer_symmetric",
            "tensors": [{"tensor_name": "weights", "dtype": "int8", "shape": [out_features, in_features],
                         "blob_offset_bytes": offset, "blob_length_bytes": layer_weights.size,
                         "fixed_point_fractional_bits": 0}],
        }
        if layer_index < len(hidden_widths):
            multiplier, shift_bits = requantization_per_hidden_layer[layer_index]
            layer["requantization"] = {"multiplier_uint8": multiplier, "shift_bits": shift_bits, "apply_relu": True}
        layers.append(layer)
    metadata = {"format_version": 1, "model_name": network_name, "layers": layers}

    json_path = output_directory / f"{network_name}.eclipse.json"
    blob_path = output_directory / f"{network_name}.eclipse.bin"
    json_path.write_text(json.dumps(metadata, indent=1) + "\n")
    blob_path.write_bytes(bytes(blob))
    load_validated_eclipse_ir(json_path, blob_path)
    compile_summary = compile_model_to_calculator_build(json_path, blob_path, output_directory)

    golden_bytes = golden_logits.astype("<i4").tobytes()
    convert_raw_bytes_to_archived_appvar(golden_bytes, "MLPGOU", output_directory)
    summary = {
        "network": network_name,
        "widths": widths,
        "requantization_per_hidden_layer": requantization_per_hidden_layer,
        "compiled_layers": len(compile_summary["layers"]),
        "golden_logit_max_abs": int(np.abs(golden_logits).max()),
        "golden_argmax_counts": np.bincount(golden_logits.argmax(axis=1), minlength=OUTPUT_CLASSES).tolist(),
    }
    return summary


def main() -> None:
    images = load_test_images_uint8()
    summaries = []
    for network_index, (network_name, hidden_widths) in enumerate(HELD_OUT_LAYER_WIDTHS.items()):
        summaries.append(make_network(network_name, hidden_widths, images, seed=2026 + network_index))
        print(json.dumps(summaries[-1]))
    (OUTPUT_ROOT / "manifest.json").write_text(json.dumps(summaries, indent=1) + "\n")


if __name__ == "__main__":
    main()

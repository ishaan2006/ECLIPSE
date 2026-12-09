"""Build the archived AppVars that program MLPINF reads in place (P2-T04). Host only.

Inputs: the frozen IR of the INT8 MNIST MLP (models/mnist_int8_mlp) and MNIST 16x16 test images 0..999.
Outputs (build/P2-T04/): one .8xv per AppVar, converted with CEdev's convbin with the archived flag (-r):
  MLPW     21120 bytes  IR weight blob (layer 1, 2, 3 in order)
  MLPZ     21120 bytes  the same weights as uint8 = int8 + 128 (E006 rung 2)
  MLPI1..4 64000 bytes  250 images each, uint8 pixels, image k = MLPI(k // 250 + 1) at offset (k % 250) * 256
  MLPLBL   1000 bytes   labels
  MLPGOU   40000 bytes  expected int32 little-endian logits for all 1000 images (from the host reference)
The first 100 expected logits must equal the frozen golden logits in models/mnist_int8_mlp/golden (FAIL_FAST).
Also writes build/P2-T04/manifest.json with SHA-256 of every file, host accuracy, and FNV-1a 32 over the logits.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.fnv1a_32 import fnv1a_32
from reference.int8_mlp_reference import run_int8_mlp_forward_for_one_image
from reference.validate_eclipse_ir import load_validated_eclipse_ir, read_tensor_as_numpy
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

CONVBIN_PATH = REPOSITORY_ROOT / "CEdev/bin/convbin"
MODEL_DIRECTORY = REPOSITORY_ROOT / "models/mnist_int8_mlp"
DATASET_DIRECTORY = REPOSITORY_ROOT / "datasets/mnist16"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/P2-T04"
NUMBER_OF_IMAGES = 1000
IMAGES_PER_IMAGE_APPVAR = 250
NUMBER_OF_GOLDEN_IMAGES_FROZEN = 100
PIXELS_PER_IMAGE = 256
NUMBER_OF_CLASSES = 10



def main() -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    model_metadata, blob = load_validated_eclipse_ir(
        MODEL_DIRECTORY / "mnist_int8_mlp.eclipse.json", MODEL_DIRECTORY / "mnist_int8_mlp.eclipse.bin"
    )
    weights_per_layer = [read_tensor_as_numpy(blob, layer["tensors"][0]) for layer in model_metadata["layers"]]
    requantization = [
        (layer["requantization"]["multiplier_uint8"], layer["requantization"]["shift_bits"])
        for layer in model_metadata["layers"][:2]
    ]

    test_pixels = np.load(DATASET_DIRECTORY / "test_images.npy").reshape(-1, PIXELS_PER_IMAGE)
    test_labels = np.load(DATASET_DIRECTORY / "test_labels.npy").astype(np.uint8)
    pixels_1000 = np.ascontiguousarray(test_pixels[:NUMBER_OF_IMAGES].astype(np.uint8))
    labels_1000 = test_labels[:NUMBER_OF_IMAGES]

    expected_logits = np.zeros((NUMBER_OF_IMAGES, NUMBER_OF_CLASSES), dtype="<i4")
    host_predicted_classes = np.zeros(NUMBER_OF_IMAGES, dtype=np.int64)
    for image_index in range(NUMBER_OF_IMAGES):
        _, _, logits = run_int8_mlp_forward_for_one_image(pixels_1000[image_index], weights_per_layer, requantization)
        expected_logits[image_index] = logits.astype("<i4")
        host_predicted_classes[image_index] = int(np.argmax(logits))

    frozen_golden_logits = np.frombuffer(
        (MODEL_DIRECTORY / "golden/logits_int32_100x10.bin").read_bytes(), dtype="<i4"
    ).reshape(NUMBER_OF_GOLDEN_IMAGES_FROZEN, NUMBER_OF_CLASSES)
    if not np.array_equal(expected_logits[:NUMBER_OF_GOLDEN_IMAGES_FROZEN], frozen_golden_logits):
        raise ValueError("first 100 logits differ from the frozen golden vectors; refusing to build AppVars")

    host_accuracy_correct = int(np.sum(host_predicted_classes == labels_1000))
    logits_bytes = expected_logits.tobytes()
    weights_blob_bytes = blob[: 16384 + 4096 + 640]
    appvar_files = {"MLPW": weights_blob_bytes}
    # E006 rung 2 (zero point): uint8 = int8 + 128, same layout (MLP_ZERO_POINT_WEIGHTS in src/main.c).
    appvar_files["MLPZ"] = bytes((weight_byte + 128) & 0xFF for weight_byte in weights_blob_bytes)
    for appvar_index in range(NUMBER_OF_IMAGES // IMAGES_PER_IMAGE_APPVAR):
        first = appvar_index * IMAGES_PER_IMAGE_APPVAR
        appvar_files[f"MLPI{appvar_index + 1}"] = pixels_1000[first : first + IMAGES_PER_IMAGE_APPVAR].tobytes()
    appvar_files["MLPLBL"] = labels_1000.tobytes()
    appvar_files["MLPGOU"] = logits_bytes

    manifest = {
        "format_version": 1,
        "program": "MLPINF",
        "source_ir": "models/mnist_int8_mlp/mnist_int8_mlp.eclipse.json",
        "number_of_images": NUMBER_OF_IMAGES,
        "host_reference_correct_count_1000": host_accuracy_correct,
        "host_reference_accuracy_percent_1000": 100.0 * host_accuracy_correct / NUMBER_OF_IMAGES,
        "host_fnv1a_32_of_all_logits_bytes": fnv1a_32(logits_bytes),
        "appvars": {},
    }
    for appvar_name, appvar_bytes in appvar_files.items():
        appvar_path = convert_raw_bytes_to_archived_appvar(appvar_bytes, appvar_name, OUTPUT_DIRECTORY)
        manifest["appvars"][appvar_name] = {
            "raw_bytes": len(appvar_bytes),
            "raw_sha256": hashlib.sha256(appvar_bytes).hexdigest(),
            "appvar_file": str(appvar_path.relative_to(REPOSITORY_ROOT)),
        }
    (OUTPUT_DIRECTORY / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: manifest[key] for key in manifest if key != "appvars"}, indent=2))


if __name__ == "__main__":
    main()

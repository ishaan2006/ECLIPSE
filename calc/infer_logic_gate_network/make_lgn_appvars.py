"""Build the archived AppVars that program LGNINF reads in place (P2-T06). Host only.

Inputs: the frozen logic gate network (models/mnist_logic_gate_network): the gate table and the 100 golden cases.
Outputs (build/P2-T06/), converted with CEdev's convbin with the archived flag (-r):
  LGNG01..LGNG04  40000 bytes each: 8000 gate records of 5 bytes per layer (layer 1..4), in gate order
  LGNGIN          25600 bytes: 100 golden images, uint8 pixels (256 per image)
  LGNGOU          2000 bytes: expected class counts, uint16 little-endian, 100 images x 10 classes
A manifest with SHA-256 values is written to build/P2-T06/manifest.json. The golden files are checked
against their own manifest first (FAIL_FAST).
"""

import hashlib
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

CONVBIN_PATH = REPOSITORY_ROOT / "CEdev/bin/convbin"
MODEL_DIRECTORY = REPOSITORY_ROOT / "models/mnist_logic_gate_network"
GOLDEN_DIRECTORY = MODEL_DIRECTORY / "golden"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/P2-T06"
GATES_PER_LAYER = 8000
GATE_RECORD_BYTES = 5
NUMBER_OF_LAYERS = 4
MAXIMUM_APPVAR_BYTES = 65512


def verify_golden_files_against_their_manifest() -> dict:
    manifest = json.loads((GOLDEN_DIRECTORY / "manifest.json").read_text())
    for file_name, expected in manifest["files"].items():
        file_bytes = (GOLDEN_DIRECTORY / file_name).read_bytes()
        if hashlib.sha256(file_bytes).hexdigest() != expected["sha256"]:
            raise ValueError(f"golden file {file_name} does not match its manifest hash")
    return manifest


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    golden_manifest = verify_golden_files_against_their_manifest()
    gate_bytes = (MODEL_DIRECTORY / "mnist_logic_gate_network.gates.bin").read_bytes()
    bytes_per_layer = GATES_PER_LAYER * GATE_RECORD_BYTES
    if len(gate_bytes) != bytes_per_layer * NUMBER_OF_LAYERS:
        raise ValueError(f"gate table is {len(gate_bytes)} bytes, expected {bytes_per_layer * NUMBER_OF_LAYERS}")
    appvar_files = {}
    for layer_index in range(NUMBER_OF_LAYERS):
        start = layer_index * bytes_per_layer
        appvar_files[f"LGNG0{layer_index + 1}"] = gate_bytes[start : start + bytes_per_layer]
    appvar_files["LGNGIN"] = (GOLDEN_DIRECTORY / "inputs_pixels_uint8_100x256.bin").read_bytes()
    appvar_files["LGNGOU"] = (GOLDEN_DIRECTORY / "class_true_counts_uint16_le_100x10.bin").read_bytes()

    manifest = {
        "format_version": 1,
        "program": "LGNINF",
        "source_model": "models/mnist_logic_gate_network",
        "gates_per_appvar": GATES_PER_LAYER,
        "golden_cases": golden_manifest["number_of_cases"],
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
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    sys.exit(main())

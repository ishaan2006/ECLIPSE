"""P4-T01: minimal ECLIPSE compiler. Host only.

Input: an ECLIPSE IR model (<name>.eclipse.json plus <name>.eclipse.bin), validated by reference/validate_eclipse_ir.py.
Output folder (for example build/P4-T01/mnist_int8_mlp):
  eclipse_model_layers.h   generated C header: layer table, kernel ids, requantization constants, archive names
  ECLWGT.8xv               archived AppVar with the weight blob (bytes 0 .. end of the last dense tensor)
  manifest.json            SHA-256 of every file, layer summary

Rule table (SIMPLE FIRST, manual 4.4): one kernel per layer, chosen from layer_type and the presence of a
requantization object. Hidden layers use dense_int8_requant_relu. The last layer (no requantization) uses
dense_int8_accumulators and returns raw int32 logits. Anything else fails fast.

The calculator side is one generic runner: calc/eclipse_compiled_dense_int8/src/main.c includes the generated header.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.validate_eclipse_ir import load_validated_eclipse_ir
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

WEIGHTS_APPVAR_NAME = "ECLWGT"
KERNEL_ID_DENSE_INT8_REQUANT_RELU = 1
KERNEL_ID_DENSE_INT8_ACCUMULATORS = 2
DEFAULT_MODEL_JSON_PATH = REPOSITORY_ROOT / "models/mnist_int8_mlp/mnist_int8_mlp.eclipse.json"


def choose_kernel_for_layer(layer: dict, is_last_layer: bool) -> int:
    """Rule table. Returns the kernel id used in the generated header. Raises ValueError for unknown layers."""
    if layer["layer_type"] != "dense_int8":
        raise ValueError(f"no kernel for layer_type {layer['layer_type']!r} in layer {layer['layer_name']!r}")
    has_requantization = "requantization" in layer
    if has_requantization == is_last_layer:
        raise ValueError(
            f"layer {layer['layer_name']!r}: the last layer must have no requantization, hidden layers must have it"
        )
    if has_requantization:
        if not layer["requantization"]["apply_relu"]:
            raise ValueError(f"layer {layer['layer_name']!r}: only ReLU requantization is implemented")
        return KERNEL_ID_DENSE_INT8_REQUANT_RELU
    return KERNEL_ID_DENSE_INT8_ACCUMULATORS


def describe_layers_for_header(model_metadata: dict, blob: bytes) -> list[dict]:
    """Checks shapes and tensor placement of every layer, and returns one descriptor per layer (FAIL FAST)."""
    layers = model_metadata["layers"]
    if not layers:
        raise ValueError("the model has no layers")
    previous_output_features = layers[0]["input_shape"][0]
    descriptors = []
    for layer_index, layer in enumerate(layers):
        if len(layer["input_shape"]) != 1 or len(layer["output_shape"]) != 1:
            raise ValueError(f"layer {layer['layer_name']!r}: only flat (vector) activations are supported")
        input_features = layer["input_shape"][0]
        output_features = layer["output_shape"][0]
        if input_features != previous_output_features:
            raise ValueError(
                f"layer {layer['layer_name']!r} takes {input_features} inputs but the previous layer gives "
                f"{previous_output_features}"
            )
        kernel_id = choose_kernel_for_layer(layer, is_last_layer=(layer_index == len(layers) - 1))
        weight_tensor = layer["tensors"][0]
        if weight_tensor["dtype"] != "int8" or weight_tensor["shape"] != [output_features, input_features]:
            raise ValueError(f"layer {layer['layer_name']!r}: weights must be int8 with shape [out, in]")
        requantization = layer.get("requantization", {"multiplier_uint8": 0, "shift_bits": 1})
        if not 1 <= requantization["shift_bits"] <= 31:
            raise ValueError(f"layer {layer['layer_name']!r}: shift_bits {requantization['shift_bits']} out of range")
        descriptors.append(
            {
                "layer_name": layer["layer_name"],
                "kernel_id": kernel_id,
                "input_features": input_features,
                "output_features": output_features,
                "weight_offset_bytes": weight_tensor["blob_offset_bytes"],
                "requant_multiplier_uint8": requantization["multiplier_uint8"],
                "requant_shift_bits": requantization["shift_bits"],
            }
        )
        previous_output_features = output_features
    return descriptors


def render_generated_header(model_name: str, descriptors: list[dict], weights_first_bytes: bytes, source_name: str) -> str:
    maximum_activation_features = max(d["output_features"] for d in descriptors[:-1]) if len(descriptors) > 1 else 0
    first_bytes_text = ", ".join(f"0x{byte:02X}" for byte in weights_first_bytes)
    layer_rows = "\n".join(
        f"    {{{d['kernel_id']}, {d['input_features']}, {d['output_features']}, {d['weight_offset_bytes']}, "
        f"{d['requant_multiplier_uint8']}, {d['requant_shift_bits']}}},  /* {d['layer_name']} */"
        for d in descriptors
    )
    return f"""/* GENERATED by compiler/eclipse_compile.py from {source_name}. Do not edit. */
#ifndef ECLIPSE_MODEL_LAYERS_H
#define ECLIPSE_MODEL_LAYERS_H
#include <stdint.h>

#define ECLIPSE_MODEL_NAME "{model_name}"
#define ECLIPSE_NUMBER_OF_LAYERS {len(descriptors)}
#define ECLIPSE_INPUT_FEATURES {descriptors[0]['input_features']}
#define ECLIPSE_NUMBER_OF_OUTPUT_CLASSES {descriptors[-1]['output_features']}
#define ECLIPSE_MAXIMUM_ACTIVATION_FEATURES {maximum_activation_features}
#define ECLIPSE_WEIGHTS_APPVAR_NAME "{WEIGHTS_APPVAR_NAME}"
#define ECLIPSE_WEIGHTS_FIRST_BYTES_EXPECTED {{{first_bytes_text}}}
#define ECLIPSE_KERNEL_DENSE_INT8_REQUANT_RELU {KERNEL_ID_DENSE_INT8_REQUANT_RELU}
#define ECLIPSE_KERNEL_DENSE_INT8_ACCUMULATORS {KERNEL_ID_DENSE_INT8_ACCUMULATORS}

/* One row per layer, in order. The last row must be the accumulator kernel. */
typedef struct {{
    unsigned int kernel_id;
    unsigned int input_features;
    unsigned int output_features;
    unsigned long weight_offset_bytes;
    unsigned int requant_multiplier_uint8;
    unsigned int requant_shift_bits;
}} eclipse_layer_descriptor_t;

static const eclipse_layer_descriptor_t ECLIPSE_LAYERS[ECLIPSE_NUMBER_OF_LAYERS] = {{
{layer_rows}
}};

#endif
"""


def compile_model_to_calculator_build(model_json_path: Path, blob_path: Path, output_directory: Path) -> dict:
    model_metadata, blob = load_validated_eclipse_ir(model_json_path, blob_path)
    descriptors = describe_layers_for_header(model_metadata, blob)
    weights_blob_bytes = blob[: max(d["weight_offset_bytes"] + d["input_features"] * d["output_features"] for d in descriptors)]
    output_directory.mkdir(parents=True, exist_ok=True)

    header_text = render_generated_header(
        model_metadata["model_name"], descriptors, weights_blob_bytes[:4], model_json_path.name
    )
    header_path = output_directory / "eclipse_model_layers.h"
    header_path.write_text(header_text)
    weights_appvar_path = convert_raw_bytes_to_archived_appvar(weights_blob_bytes, WEIGHTS_APPVAR_NAME, output_directory)

    manifest = {
        "format_version": 1,
        "model_name": model_metadata["model_name"],
        "source_ir": model_json_path.name,
        "layers": descriptors,
        "weights_appvar": {
            "name": WEIGHTS_APPVAR_NAME,
            "raw_bytes": len(weights_blob_bytes),
            "raw_sha256": hashlib.sha256(weights_blob_bytes).hexdigest(),
            "appvar_file": weights_appvar_path.name,
        },
        "header_sha256": hashlib.sha256(header_text.encode()).hexdigest(),
    }
    (output_directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argument_list=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ir", type=Path, default=DEFAULT_MODEL_JSON_PATH, help="model .eclipse.json")
    parser.add_argument("--output", type=Path, required=True, help="output folder for the header and AppVar")
    arguments = parser.parse_args(argument_list)
    blob_path = arguments.ir.with_suffix(".bin")
    manifest = compile_model_to_calculator_build(arguments.ir, blob_path, arguments.output)
    print(json.dumps({"layers": len(manifest["layers"]), "weights_bytes": manifest["weights_appvar"]["raw_bytes"]}))


if __name__ == "__main__":
    main()

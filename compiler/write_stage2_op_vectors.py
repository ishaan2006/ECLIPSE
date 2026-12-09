"""P5-T01.3.1: host op vectors for the Stage 2 calculator ops (golden/stage2_ops). Host only.

Each op gets raw little-endian binary inputs and expected outputs, and a manifest with FNV-1a 32 hashes.
Every expected output comes from reference/stage2_ternary_llama_reference.py or reference/integer_llama_reference.py.
The inputs are real: the normed input of layer 0 is RMSNorm (layer 0, FFN weight) of the embedding row of BOS, and the
w1, w3 and w2 matrices are the IR's own packed bytes for layer 0 (not re-quantized).
Label: host-int. No calculator or emulator numbers here.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from reference.fnv1a_32 import fnv1a_32
from reference.integer_llama_reference import (
    build_exponent_table_q16,
    build_sigmoid_table_q16,
    rmsnorm_q16,
    silu_q16,
    softmax_q16,
)
from reference.stage2_ternary_llama_reference import (
    BEGINNING_OF_SEQUENCE_TOKEN_ID,
    DEFAULT_IR_BLOB,
    DEFAULT_IR_JSON,
    SCALE_GROUP_SIZE_INPUTS,
    STAGE2_MODEL_ARGUMENTS,
    Stage2Config,
    build_rope_tables_q16,
    load_stage2_integer_llama_from_eclipse_ir,
    rotate_pairs_q16,
    run_ternary_linear_with_group_scales_q16,
)
from reference.validate_eclipse_ir import load_validated_eclipse_ir

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIRECTORY = REPOSITORY_ROOT / "golden/stage2_ops"
ROPE_POSITION = 5
SOFTMAX_LENGTH = 128
LAYER_INDEX = 0
MEASUREMENT_LABEL = "host-int (reference/stage2_ternary_llama_reference.py and reference/integer_llama_reference.py)"


def write_binary_vector(output_directory: Path, file_name: str, payload: bytes) -> dict:
    (output_directory / file_name).write_bytes(payload)
    return {"file": file_name, "bytes": len(payload), "fnv1a32": fnv1a_32(payload)}


def raw_tensor_bytes(blob: bytes, layer: dict, tensor_name: str) -> bytes:
    tensor = next(tensor for tensor in layer["tensors"] if tensor["tensor_name"] == tensor_name)
    start = tensor["blob_offset_bytes"]
    return blob[start:start + tensor["blob_length_bytes"]]


def build_op_vectors(ir_json_path: Path, ir_blob_path: Path) -> tuple[dict, dict]:
    """Returns (binary payloads by file name, manifest). Payload order is fixed so the manifest is reproducible."""
    model = load_stage2_integer_llama_from_eclipse_ir(ir_json_path, ir_blob_path)
    metadata, blob = load_validated_eclipse_ir(ir_json_path, ir_blob_path)
    layers_by_name = {layer["layer_name"]: layer for layer in metadata["layers"]}
    config = Stage2Config(**STAGE2_MODEL_ARGUMENTS)
    layer_prefix = f"layer{LAYER_INDEX}"

    beginning_of_sequence_embedding_q16 = (
        model.embedding_codes_int8[BEGINNING_OF_SEQUENCE_TOKEN_ID].astype(np.int64)
        * model.embedding_row_scale_q16[BEGINNING_OF_SEQUENCE_TOKEN_ID].astype(np.int64))
    normed_q16 = rmsnorm_q16(beginning_of_sequence_embedding_q16, model.ffn_norm_q12[LAYER_INDEX])
    w1_output_q16 = run_ternary_linear_with_group_scales_q16(normed_q16, model.layers[LAYER_INDEX]["w1"])
    w3_output_q16 = run_ternary_linear_with_group_scales_q16(normed_q16, model.layers[LAYER_INDEX]["w3"])
    wq_output_q16 = run_ternary_linear_with_group_scales_q16(
        rmsnorm_q16(beginning_of_sequence_embedding_q16, model.attention_norm_q12[LAYER_INDEX]),
        model.layers[LAYER_INDEX]["wq"])
    cos_table_q16, sin_table_q16 = build_rope_tables_q16(config, ROPE_POSITION + 1)
    cos_row_q16, sin_row_q16 = cos_table_q16[ROPE_POSITION], sin_table_q16[ROPE_POSITION]
    rope_expected_q16 = rotate_pairs_q16(wq_output_q16, cos_row_q16, sin_row_q16, config.head_size)
    exponent_table = build_exponent_table_q16()
    sigmoid_table = build_sigmoid_table_q16()
    softmax_scores_q16 = w1_output_q16[:SOFTMAX_LENGTH]
    softmax_expected_q16 = softmax_q16(softmax_scores_q16, exponent_table)
    silu_expected_q16 = (silu_q16(w1_output_q16, sigmoid_table) * w3_output_q16) >> 16

    w1_layer = layers_by_name[f"{layer_prefix}.w1"]
    payloads = {
        "rmsnorm_input_embedding_bos_q16_int32.bin": beginning_of_sequence_embedding_q16.astype("<i4").tobytes(),
        "rmsnorm_weight_ffn_layer0_q12_int16.bin": model.ffn_norm_q12[LAYER_INDEX].astype("<i2").tobytes(),
        "rmsnorm_expected_output_q16_int32.bin": normed_q16.astype("<i4").tobytes(),
        "lut_w1_layer0_weights_packed_2bit.bin": raw_tensor_bytes(blob, w1_layer, "weights"),
        "lut_w1_layer0_group_scales_q88_uint16.bin": raw_tensor_bytes(blob, w1_layer, "scales"),
        "lut_w1_layer0_expected_output_q16_int32.bin": w1_output_q16.astype("<i4").tobytes(),
        "rope_input_wq_layer0_q16_int32.bin": wq_output_q16.astype("<i4").tobytes(),
        "rope_cos_row_position5_q16_int32.bin": cos_row_q16.astype("<i4").tobytes(),
        "rope_sin_row_position5_q16_int32.bin": sin_row_q16.astype("<i4").tobytes(),
        "rope_expected_output_q16_int32.bin": rope_expected_q16.astype("<i4").tobytes(),
        "softmax_input_w1_first128_q16_int32.bin": softmax_scores_q16.astype("<i4").tobytes(),
        "softmax_exponent_table_q16_int32.bin": exponent_table.astype("<i4").tobytes(),
        "softmax_expected_output_q16_int32.bin": softmax_expected_q16.astype("<i4").tobytes(),
        "silu_input_gate_w1_q16_int32.bin": w1_output_q16.astype("<i4").tobytes(),
        "silu_input_up_w3_q16_int32.bin": w3_output_q16.astype("<i4").tobytes(),
        "silu_sigmoid_table_q16_int32.bin": sigmoid_table.astype("<i4").tobytes(),
        "silu_expected_output_q16_int32.bin": silu_expected_q16.astype("<i4").tobytes(),
    }
    return payloads, _manifest_for_payloads(payloads, config, metadata)


def _manifest_for_payloads(payloads: dict, config: Stage2Config, metadata: dict) -> dict:
    scale_block_count = config.dim // SCALE_GROUP_SIZE_INPUTS
    return {
        "model_name": metadata["model_name"],
        "measurement_label": MEASUREMENT_LABEL,
        "layer_index": LAYER_INDEX,
        "beginning_of_sequence_token_id": BEGINNING_OF_SEQUENCE_TOKEN_ID,
        "rope_position": ROPE_POSITION,
        "softmax_length": SOFTMAX_LENGTH,
        "lut_w1_input_features": config.dim,
        "lut_w1_output_features": config.hidden_dim,
        "lut_w1_scale_blocks_per_output": scale_block_count,
        "hash_definition": "FNV-1a 32 over the raw little-endian file bytes",
        "files": {name: {"bytes": len(data), "fnv1a32": fnv1a_32(data)} for name, data in payloads.items()},
    }


def write_op_vectors(output_directory: Path, ir_json_path: Path, ir_blob_path: Path) -> dict:
    payloads, manifest = build_op_vectors(ir_json_path, ir_blob_path)
    output_directory.mkdir(parents=True, exist_ok=True)
    for file_name, data in payloads.items():
        (output_directory / file_name).write_bytes(data)
    (output_directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--ir-json", type=Path, default=REPOSITORY_ROOT / DEFAULT_IR_JSON)
    parser.add_argument("--ir-blob", type=Path, default=REPOSITORY_ROOT / DEFAULT_IR_BLOB)
    arguments = parser.parse_args()
    manifest = write_op_vectors(arguments.output_directory, arguments.ir_json, arguments.ir_blob)
    print(json.dumps({"files": len(manifest["files"])}))


if __name__ == "__main__":
    main()

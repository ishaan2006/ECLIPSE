"""P4-T07: export the Stage 2 ternary g128 student (E016 winner, no rotation) to ECLIPSE IR. Host only.

Input: a student checkpoint from train/train_stage2_ternary_student.py (latent float weights, rotation "none").
Each ternary linear layer (wq, wk, wv, wo, w1, w2, w3 of every block) becomes one IR layer of type dense_ternary_g128:
  weights  ternary_2bit_packed [out, in]   2-bit slots, row-major (reference/ternary_packing.py)
  scales   uint16 [out, in / 128]          Q8.8 (value * 256), one per group of 128 inputs
Layers are independent matrices (model "layer_connection": "independent"), not a chain.

Model-level tensors (P5-T01.1), read from the same blob and listed in the IR "tensors" field:
  tok_embeddings_int8 [vocab, dim] int8 with tok_embeddings_row_scale_q16 [vocab] int32 (tied with the output head)
  layer{i}.attention_norm_q12, layer{i}.ffn_norm_q12, norm_q12 [dim] int16 (Q12)
RoPE tables are not stored: they are computed on the host from the formula in the stage 2 memory budget.
The export then reports the validation loss of three models, all on CPU with the teacher script's fixed validation
batches: float scales, Q8.8 scales, and the integer forms of everything (read back from the blob bytes), so the cost
of every integer format is measured, not assumed.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
# llama2.c has its own train.py, which would shadow the repository's train/ folder while it is on sys.path. The teacher
# helpers import llama2.c's model.py by name, so the path is added only for those imports and removed again afterwards.
_SYS_PATH_BEFORE_IMPORTS = list(sys.path)
sys.path[:0] = [str(REPOSITORY_ROOT / "train"), str(REPOSITORY_ROOT), str(REPOSITORY_ROOT / "third_party/llama2.c")]

from model import ModelArgs, Transformer
from train_stage2_teacher import VALID_TOKENS_PATH, evaluate_validation_loss

from reference.stage2_integer_forms import (
    dequantize_embedding_rows_from_int8_with_q16_scales,
    dequantize_norm_weight_from_int16_q12,
    quantize_embedding_rows_to_int8_with_q16_scales,
    quantize_norm_weight_to_int16_q12,
)
from reference.ternary_group_quantizer import quantize_weight_matrix_to_ternary_groups_numpy
from reference.ternary_packing import pack_ternary_codes_into_two_bit_slots, unpack_two_bit_slots_into_ternary_codes
from reference.validate_eclipse_ir import read_tensor_as_numpy, validate_eclipse_ir

sys.path[:] = _SYS_PATH_BEFORE_IMPORTS

TERNARY_GROUP_SIZE = 128
SCALE_FIXED_POINT_ONE = 256  # Q8.8
MAXIMUM_Q88_SCALE_VALUE = 65535
TERNARY_LINEAR_NAMES = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")
ATTENTION_NAMES = ("wq", "wk", "wv", "wo")
DEFAULT_OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.1"
DEFAULT_MODEL_NAME = "stage2_ternary_g128_student"
EMBEDDING_STATE_KEY = "tok_embeddings.weight"
OUTPUT_HEAD_STATE_KEY = "output.weight"
FINAL_NORM_STATE_KEY = "norm.weight"
NUMPY_DTYPE_FOR_INTEGER_FORM = {"int8": "<i1", "int16": "<i2", "int32": "<i4"}
NORM_FIXED_POINT_FRACTIONAL_BITS = 12


def ternary_linear_state_dict_keys(layer_index: int) -> list[tuple[str, str]]:
    """(layer_name, state_dict_key) for the ternary linear layers of one block, in a fixed order."""
    keys = []
    for name in TERNARY_LINEAR_NAMES:
        owner = "attention" if name in ATTENTION_NAMES else "feed_forward"
        keys.append((f"layer{layer_index}.{name}", f"layers.{layer_index}.{owner}.{name}.weight"))
    return keys


def _state_dict_key_for_layer_name(layer_name: str, number_of_layers: int) -> str:
    for layer_index in range(number_of_layers):
        for candidate_name, key in ternary_linear_state_dict_keys(layer_index):
            if candidate_name == layer_name:
                return key
    raise ValueError(f"no ternary layer named {layer_name!r} in a model with {number_of_layers} layers")


def _align_to_four_bytes(blob: bytearray) -> None:
    blob.extend(b"\x00" * ((-len(blob)) % 4))


def norm_state_keys_with_integer_form_names(number_of_layers: int) -> list[tuple[str, str]]:
    """(integer_form_tensor_name, state_dict_key) for every RMSNorm weight, in a fixed order."""
    names = []
    for layer_index in range(number_of_layers):
        names.append((f"layer{layer_index}.attention_norm_q12", f"layers.{layer_index}.attention_norm.weight"))
        names.append((f"layer{layer_index}.ffn_norm_q12", f"layers.{layer_index}.ffn_norm.weight"))
    names.append(("norm_q12", FINAL_NORM_STATE_KEY))
    return names


def build_ternary_ir_from_named_matrices(named_float_weights: list[tuple[str, np.ndarray]], model_name: str):
    """Returns (ir_metadata dict, blob bytes, per-layer statistics). Raises ValueError on any impossible condition."""
    if not named_float_weights:
        raise ValueError("no matrices to export")
    blob = bytearray()
    layers = []
    statistics = []
    for layer_name, float_weights in named_float_weights:
        output_size, input_size = float_weights.shape
        codes, scales = quantize_weight_matrix_to_ternary_groups_numpy(float_weights, TERNARY_GROUP_SIZE)
        scales_q88 = np.round(scales * SCALE_FIXED_POINT_ONE).astype(np.int64)
        if scales_q88.max() > MAXIMUM_Q88_SCALE_VALUE:
            raise ValueError(f"{layer_name}: a scale exceeds the Q8.8 range (max {scales.max()})")
        group_has_codes = (codes.reshape(output_size, input_size // TERNARY_GROUP_SIZE, TERNARY_GROUP_SIZE) != 0).any(axis=2)
        if (group_has_codes & (scales_q88 == 0)).any():
            raise ValueError(f"{layer_name}: a non-zero group scale rounds to zero in Q8.8")
        relative_error = np.abs(scales_q88 / SCALE_FIXED_POINT_ONE - scales) / np.where(scales == 0, 1.0, scales)

        packed_weights = pack_ternary_codes_into_two_bit_slots(codes.reshape(-1)).tobytes()
        weights_offset = len(blob)
        blob.extend(packed_weights)
        _align_to_four_bytes(blob)
        scales_bytes = scales_q88.astype("<u2").tobytes()
        scales_offset = len(blob)
        blob.extend(scales_bytes)
        _align_to_four_bytes(blob)

        layers.append({
            "layer_name": layer_name,
            "layer_type": "dense_ternary_g128",
            "input_shape": [input_size],
            "output_shape": [output_size],
            "group_size_inputs": TERNARY_GROUP_SIZE,
            "weight_format": "ternary_2bit_slots",
            "tensors": [
                {"tensor_name": "weights", "dtype": "ternary_2bit_packed", "shape": [output_size, input_size],
                 "blob_offset_bytes": weights_offset, "blob_length_bytes": len(packed_weights)},
                {"tensor_name": "scales", "dtype": "uint16", "shape": [output_size, input_size // TERNARY_GROUP_SIZE],
                 "blob_offset_bytes": scales_offset, "blob_length_bytes": len(scales_bytes),
                 "fixed_point_fractional_bits": 8},
            ],
        })
        statistics.append({
            "layer_name": layer_name,
            "output_size": output_size,
            "input_size": input_size,
            "zero_code_fraction": float((codes == 0).mean()),
            "maximum_relative_scale_error_q88": float(relative_error.max()),
            "mean_relative_scale_error_q88": float(relative_error.mean()),
        })
    metadata = {"format_version": 1, "model_name": model_name, "layer_connection": "independent", "layers": layers}
    validate_eclipse_ir(metadata, len(blob))
    return metadata, bytes(blob), statistics


def append_integer_form_tensors(metadata: dict, blob: bytes, state: dict, number_of_layers: int) -> tuple[dict, bytes]:
    """Appends the tied embedding (int8 + Q16 row scales) and the RMSNorm weights (int16 Q12) to the blob and to
    metadata["tensors"]. Returns (statistics per tensor, new blob). Raises ValueError if the output head is not tied."""
    if not torch.equal(state[EMBEDDING_STATE_KEY], state[OUTPUT_HEAD_STATE_KEY]):
        raise ValueError("token embedding and output head are not tied: the integer form assumes one table")
    new_blob = bytearray(blob)
    tensors = []
    statistics = {}

    def append_array(tensor_name: str, array: np.ndarray, dtype: str, fixed_point_fractional_bits: int | None) -> None:
        _align_to_four_bytes(new_blob)
        payload = np.ascontiguousarray(array).astype(NUMPY_DTYPE_FOR_INTEGER_FORM[dtype]).tobytes()
        entry = {"tensor_name": tensor_name, "dtype": dtype, "shape": list(array.shape),
                 "blob_offset_bytes": len(new_blob), "blob_length_bytes": len(payload)}
        if fixed_point_fractional_bits is not None:
            entry["fixed_point_fractional_bits"] = fixed_point_fractional_bits
        tensors.append(entry)
        new_blob.extend(payload)

    embedding = state[EMBEDDING_STATE_KEY].detach().double().numpy()
    codes, row_scale_q16 = quantize_embedding_rows_to_int8_with_q16_scales(embedding)
    append_array("tok_embeddings_int8", codes, "int8", None)
    append_array("tok_embeddings_row_scale_q16", row_scale_q16, "int32", None)
    readback = dequantize_embedding_rows_from_int8_with_q16_scales(codes, row_scale_q16)
    statistics["tok_embeddings"] = {"maximum_absolute_error": float(np.abs(readback - embedding).max()),
                                    "maximum_relative_error_to_row_max": float(
                                        (np.abs(readback - embedding).max(axis=1) / np.abs(embedding).max(axis=1)).max())}

    for tensor_name, state_key in norm_state_keys_with_integer_form_names(number_of_layers):
        weights = state[state_key].detach().double().numpy()
        q12_values = quantize_norm_weight_to_int16_q12(weights)
        append_array(tensor_name, q12_values, "int16", NORM_FIXED_POINT_FRACTIONAL_BITS)
        statistics[tensor_name] = {"maximum_absolute_error": float(np.abs(
            dequantize_norm_weight_from_int16_q12(q12_values) - weights).max())}

    metadata["tensors"] = tensors
    validate_eclipse_ir(metadata, len(new_blob))
    return statistics, bytes(new_blob)


def read_integer_form_tensors_as_state_dict_arrays(metadata: dict, blob: bytes, number_of_layers: int) -> dict:
    """Float64 arrays (keyed by state dict key) rebuilt from the blob bytes alone: what the calculator will compute with."""
    tensors_by_name = {tensor["tensor_name"]: tensor for tensor in metadata["tensors"]}
    codes = read_tensor_as_numpy(blob, tensors_by_name["tok_embeddings_int8"]).astype(np.int8)
    row_scale_q16 = read_tensor_as_numpy(blob, tensors_by_name["tok_embeddings_row_scale_q16"]).astype(np.int32)
    embedding = dequantize_embedding_rows_from_int8_with_q16_scales(codes, row_scale_q16)
    arrays = {EMBEDDING_STATE_KEY: embedding, OUTPUT_HEAD_STATE_KEY: embedding}
    for tensor_name, state_key in norm_state_keys_with_integer_form_names(number_of_layers):
        q12_values = read_tensor_as_numpy(blob, tensors_by_name[tensor_name]).astype(np.int16)
        arrays[state_key] = dequantize_norm_weight_from_int16_q12(q12_values)
    return arrays


def dequantize_ir_layer_to_float64(blob: bytes, layer: dict) -> np.ndarray:
    """Weights [out, in] as code * (scale_q88 / 256), read from the IR bytes only."""
    tensors = {tensor["tensor_name"]: tensor for tensor in layer["tensors"]}
    weights_tensor, scales_tensor = tensors["weights"], tensors["scales"]
    output_size, input_size = weights_tensor["shape"]
    packed = np.frombuffer(blob[weights_tensor["blob_offset_bytes"]:
                                weights_tensor["blob_offset_bytes"] + weights_tensor["blob_length_bytes"]], dtype=np.uint8)
    codes = unpack_two_bit_slots_into_ternary_codes(packed, output_size * input_size).reshape(output_size, input_size)
    scale_count = output_size * (input_size // TERNARY_GROUP_SIZE)
    scales_q88 = np.frombuffer(blob[scales_tensor["blob_offset_bytes"]:
                                    scales_tensor["blob_offset_bytes"] + 2 * scale_count], dtype="<u2")
    scales = scales_q88.astype(np.float64).reshape(output_size, input_size // TERNARY_GROUP_SIZE) / SCALE_FIXED_POINT_ONE
    grouped_codes = codes.reshape(output_size, input_size // TERNARY_GROUP_SIZE, TERNARY_GROUP_SIZE).astype(np.float64)
    return (grouped_codes * scales[:, :, None]).reshape(output_size, input_size)


def load_student_checkpoint(checkpoint_path: Path) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("rotation") != "none":
        raise ValueError(f"export supports rotation 'none' only, checkpoint has {checkpoint.get('rotation')!r}")
    return checkpoint


def float_weights_for_student(checkpoint: dict) -> list[tuple[str, np.ndarray]]:
    state = checkpoint["model_state_dict"]
    named = []
    for layer_index in range(checkpoint["model_arguments"]["n_layers"]):
        for layer_name, key in ternary_linear_state_dict_keys(layer_index):
            named.append((layer_name, state[key].detach().double().numpy()))
    return named


def float_scale_ternary_weights_by_state_key(named_float_weights, number_of_layers: int) -> dict[str, np.ndarray]:
    """Each ternary matrix as its codes times float64 group scales: what the trained student computes with."""
    weights_by_key = {}
    for layer_name, float_weights in named_float_weights:
        key = _state_dict_key_for_layer_name(layer_name, number_of_layers)
        codes, scales = quantize_weight_matrix_to_ternary_groups_numpy(float_weights, TERNARY_GROUP_SIZE)
        grouped_codes = codes.reshape(codes.shape[0], -1, TERNARY_GROUP_SIZE).astype(np.float64)
        weights_by_key[key] = (grouped_codes * scales[:, :, None]).reshape(codes.shape)
    return weights_by_key


def build_eval_model(checkpoint: dict, ternary_weights_by_key: dict[str, np.ndarray]) -> Transformer:
    model = Transformer(ModelArgs(**checkpoint["model_arguments"]))
    state = {name: tensor.clone() for name, tensor in checkpoint["model_state_dict"].items()}
    for key, weights in ternary_weights_by_key.items():
        state[key] = torch.from_numpy(weights).float()
    model.load_state_dict(state)
    return model


def export_student(checkpoint_path: Path, output_directory: Path, model_name: str) -> dict:
    checkpoint = load_student_checkpoint(checkpoint_path)
    named_float_weights = float_weights_for_student(checkpoint)
    metadata, blob, statistics = build_ternary_ir_from_named_matrices(named_float_weights, model_name)
    number_of_layers = checkpoint["model_arguments"]["n_layers"]
    integer_form_statistics, blob = append_integer_form_tensors(metadata, blob, checkpoint["model_state_dict"],
                                                                number_of_layers)

    output_directory.mkdir(parents=True, exist_ok=True)
    json_path = output_directory / f"{model_name}.eclipse.json"
    blob_path = output_directory / f"{model_name}.eclipse.bin"
    json_path.write_text(json.dumps(metadata, indent=1) + "\n")
    blob_path.write_bytes(blob)

    float_scale_weights = float_scale_ternary_weights_by_state_key(named_float_weights, number_of_layers)
    q88_scale_weights = {}
    for layer in metadata["layers"]:
        q88_scale_weights[_state_dict_key_for_layer_name(layer["layer_name"], number_of_layers)] = (
            dequantize_ir_layer_to_float64(blob, layer))

    validation_loss_float_scales = evaluate_validation_loss(
        build_eval_model(checkpoint, float_scale_weights), np.memmap(VALID_TOKENS_PATH, dtype="<u2", mode="r"), "cpu", 32)
    validation_loss_q88_scales = evaluate_validation_loss(
        build_eval_model(checkpoint, q88_scale_weights), np.memmap(VALID_TOKENS_PATH, dtype="<u2", mode="r"), "cpu", 32)
    integer_form_arrays = read_integer_form_tensors_as_state_dict_arrays(metadata, blob, number_of_layers)
    validation_loss_integer_forms = evaluate_validation_loss(
        build_eval_model(checkpoint, {**q88_scale_weights, **integer_form_arrays}),
        np.memmap(VALID_TOKENS_PATH, dtype="<u2", mode="r"), "cpu", 32)

    manifest = {
        "model_name": model_name,
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "ir_json": json_path.name,
        "ir_json_sha256": hashlib.sha256(json_path.read_bytes()).hexdigest(),
        "ir_blob": blob_path.name,
        "ir_blob_sha256": hashlib.sha256(blob).hexdigest(),
        "ir_blob_bytes": len(blob),
        "validation_loss_float_scales_nats": validation_loss_float_scales,
        "validation_loss_q88_scales_nats": validation_loss_q88_scales,
        "validation_loss_integer_forms_nats": validation_loss_integer_forms,
        "integer_form_statistics": integer_form_statistics,
        "matrices": statistics,
        "measurement_label": "host-CPU",
    }
    (output_directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--student-checkpoint", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    arguments = parser.parse_args()
    manifest = export_student(arguments.student_checkpoint, arguments.output_directory, arguments.model_name)
    print(json.dumps({key: manifest[key] for key in (
        "ir_blob_bytes", "validation_loss_float_scales_nats", "validation_loss_q88_scales_nats",
        "validation_loss_integer_forms_nats")}, indent=1))


if __name__ == "__main__":
    main()

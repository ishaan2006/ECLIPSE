"""Validator and reader for ECLIPSE IR (manual section 9.4). FAIL_FAST: every mismatch raises ValueError.

An ECLIPSE IR model is one JSON metadata file plus one raw little-endian binary blob. Each tensor names its
byte range inside the blob. Only the dtypes used so far are accepted (YAGNI): add others when a task needs them.
"""

import json
import math
from pathlib import Path

import numpy as np

SUPPORTED_TENSOR_DATA_TYPE_BYTES = {"int8": 1, "uint8": 1, "int16": 2, "uint16": 2, "int32": 4}
TERNARY_PACKED_DATA_TYPE = "ternary_2bit_packed"
SUPPORTED_LAYER_TYPES = {"dense_int8", "dense_ternary_g128", "parameter"}
TERNARY_GROUP_SIZE_INPUTS = 128
TERNARY_SCALE_FIXED_POINT_FRACTIONAL_BITS = 8
REQUANTIZATION_MULTIPLIER_RANGE = (1, 255)
REQUANTIZATION_SHIFT_RANGE = (1, 31)


def validate_eclipse_ir(model_metadata: dict, blob_length_bytes: int) -> None:
    """Layers form a chain (each input is the previous output) unless the model says "layer_connection": "independent"."""
    if model_metadata.get("format_version") != 1:
        raise ValueError(f"unsupported format_version {model_metadata.get('format_version')!r}")
    layers = model_metadata.get("layers")
    if not layers:
        raise ValueError("model has no layers")
    for model_level_tensor in model_metadata.get("tensors", []):
        _validate_tensor_against_blob(model_level_tensor, blob_length_bytes, "model-level")
    layer_connection = model_metadata.get("layer_connection", "chain")
    if layer_connection not in ("chain", "independent"):
        raise ValueError(f"unsupported layer_connection {layer_connection!r}")
    previous_output_shape = None
    for layer in layers:
        layer_name = layer.get("layer_name")
        if layer.get("layer_type") not in SUPPORTED_LAYER_TYPES:
            raise ValueError(f"layer {layer_name!r}: unsupported layer_type {layer.get('layer_type')!r}")
        input_shape = layer["input_shape"]
        output_shape = layer["output_shape"]
        if layer_connection == "chain" and previous_output_shape is not None and input_shape != previous_output_shape:
            raise ValueError(f"layer {layer_name!r}: input_shape {input_shape} != previous output {previous_output_shape}")
        previous_output_shape = output_shape
        tensors_by_name = {}
        for tensor in layer["tensors"]:
            _validate_tensor_against_blob(tensor, blob_length_bytes, layer_name)
            tensors_by_name[tensor["tensor_name"]] = tensor
        if layer["layer_type"] == "parameter":
            if not layer["tensors"]:
                raise ValueError(f"layer {layer_name!r}: parameter record has no tensors")
            continue
        weights = tensors_by_name.get("weights")
        if weights is None:
            raise ValueError(f"layer {layer_name!r}: missing tensor 'weights'")
        if weights["shape"] != [output_shape[0], input_shape[0]]:
            raise ValueError(
                f"layer {layer_name!r}: weights shape {weights['shape']} != [{output_shape[0]}, {input_shape[0]}]"
            )
        if layer["layer_type"] == "dense_ternary_g128":
            _validate_ternary_layer_scales(layer, tensors_by_name, layer_name)
        if "requantization" in layer:
            _validate_requantization(layer["requantization"], layer_name)


def _validate_ternary_layer_scales(layer: dict, tensors_by_name: dict, layer_name: str) -> None:
    input_size = layer["input_shape"][0]
    output_size = layer["output_shape"][0]
    if layer.get("group_size_inputs") != TERNARY_GROUP_SIZE_INPUTS:
        raise ValueError(f"layer {layer_name!r}: group_size_inputs must be {TERNARY_GROUP_SIZE_INPUTS}")
    if input_size % TERNARY_GROUP_SIZE_INPUTS:
        raise ValueError(f"layer {layer_name!r}: input size {input_size} is not a multiple of the group size")
    if tensors_by_name["weights"]["dtype"] != TERNARY_PACKED_DATA_TYPE:
        raise ValueError(f"layer {layer_name!r}: ternary weights must have dtype {TERNARY_PACKED_DATA_TYPE}")
    scales = tensors_by_name.get("scales")
    if scales is None:
        raise ValueError(f"layer {layer_name!r}: missing tensor 'scales'")
    if scales["dtype"] != "uint16" or scales.get("fixed_point_fractional_bits") != TERNARY_SCALE_FIXED_POINT_FRACTIONAL_BITS:
        raise ValueError(f"layer {layer_name!r}: scales must be uint16 with 8 fractional bits (Q8.8)")
    expected_scale_shape = [output_size, input_size // TERNARY_GROUP_SIZE_INPUTS]
    if scales["shape"] != expected_scale_shape:
        raise ValueError(f"layer {layer_name!r}: scales shape {scales['shape']} != {expected_scale_shape}")


def _validate_tensor_against_blob(tensor: dict, blob_length_bytes: int, layer_name: str) -> None:
    tensor_name = tensor["tensor_name"]
    dtype = tensor["dtype"]
    if dtype != TERNARY_PACKED_DATA_TYPE and dtype not in SUPPORTED_TENSOR_DATA_TYPE_BYTES:
        raise ValueError(f"{layer_name}.{tensor_name}: unsupported dtype {dtype!r}")
    shape = tensor["shape"]
    if not shape or any(not isinstance(dimension, int) or dimension <= 0 for dimension in shape):
        raise ValueError(f"{layer_name}.{tensor_name}: shape must be positive integers, got {shape}")
    if dtype == TERNARY_PACKED_DATA_TYPE:
        if math.prod(shape) % 4:
            raise ValueError(f"{layer_name}.{tensor_name}: 2-bit packed tensor needs a multiple of 4 codes")
        expected_length_bytes = math.prod(shape) // 4
    else:
        expected_length_bytes = math.prod(shape) * SUPPORTED_TENSOR_DATA_TYPE_BYTES[dtype]
    if tensor["blob_length_bytes"] != expected_length_bytes:
        raise ValueError(
            f"{layer_name}.{tensor_name}: blob_length_bytes {tensor['blob_length_bytes']} != {expected_length_bytes}"
        )
    offset = tensor["blob_offset_bytes"]
    if offset % 4 != 0:
        raise ValueError(f"{layer_name}.{tensor_name}: blob_offset_bytes {offset} is not 4-byte aligned")
    if offset + expected_length_bytes > blob_length_bytes:
        raise ValueError(f"{layer_name}.{tensor_name}: range exceeds blob ({blob_length_bytes} bytes)")


def _validate_requantization(requantization: dict, layer_name: str) -> None:
    multiplier = requantization["multiplier_uint8"]
    shift = requantization["shift_bits"]
    low, high = REQUANTIZATION_MULTIPLIER_RANGE
    if not low <= multiplier <= high:
        raise ValueError(f"{layer_name}: multiplier_uint8 {multiplier} outside {low}..{high}")
    low, high = REQUANTIZATION_SHIFT_RANGE
    if not low <= shift <= high:
        raise ValueError(f"{layer_name}: shift_bits {shift} outside {low}..{high}")


def load_validated_eclipse_ir(model_json_path: Path, blob_path: Path) -> tuple[dict, bytes]:
    model_metadata = json.loads(Path(model_json_path).read_text())
    blob = Path(blob_path).read_bytes()
    validate_eclipse_ir(model_metadata, len(blob))
    return model_metadata, blob


def read_tensor_as_numpy(blob: bytes, tensor: dict) -> np.ndarray:
    """Ternary 2-bit packed tensors are returned as a flat uint8 array of packed bytes (see reference/ternary_packing.py)."""
    start = tensor["blob_offset_bytes"]
    end = start + tensor["blob_length_bytes"]
    if tensor["dtype"] == TERNARY_PACKED_DATA_TYPE:
        return np.frombuffer(blob[start:end], dtype=np.uint8).copy()
    numpy_dtype = {"int8": np.int8, "uint8": np.uint8, "int16": np.dtype("<i2"), "uint16": np.dtype("<u2"),
                   "int32": np.dtype("<i4")}[tensor["dtype"]]
    return np.frombuffer(blob[start:end], dtype=numpy_dtype).reshape(tensor["shape"]).copy()

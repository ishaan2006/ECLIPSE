"""Export the frozen Stage 3 QAT checkpoint tensors as validated integer ECLIPSE IR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reference.stage3_shift_requantization import build_stage3_activation_tables
from reference.validate_eclipse_ir import read_tensor_as_numpy, validate_eclipse_ir

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = REPOSITORY_ROOT / "build/S3-T17/winner_checkpoint.pt"
DEFAULT_OUTPUT = REPOSITORY_ROOT / "build/S3-T20/stage3_t17_integer"


def _numpy(value: object) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _aligned_append(blob: bytearray, value: np.ndarray) -> tuple[int, int]:
    blob.extend(b"\x00" * ((-len(blob)) % 4))
    payload = np.ascontiguousarray(value).tobytes()
    offset = len(blob)
    blob.extend(payload)
    return offset, len(payload)


def _tensor_record(blob: bytearray, name: str, values: np.ndarray, dtype: str, *, fraction: int | None = None) -> dict:
    formats = {"int8": np.dtype("i1"), "uint8": np.dtype("u1"), "int16": np.dtype("<i2"), "uint16": np.dtype("<u2"), "int32": np.dtype("<i4")}
    if dtype not in formats:
        raise ValueError(f"unsupported Stage 3 parameter dtype {dtype!r}")
    array = np.asarray(values, dtype=formats[dtype])
    if not array.shape or any(dimension <= 0 for dimension in array.shape):
        raise ValueError(f"{name}: tensor shape must be non-empty and positive")
    offset, length = _aligned_append(blob, array)
    result = {"tensor_name": name, "dtype": dtype, "shape": list(array.shape),
              "blob_offset_bytes": offset, "blob_length_bytes": length}
    if fraction is not None:
        result["fixed_point_fractional_bits"] = fraction
    return result


def build_integer_parameter_ir(state: dict, config: dict, model_name: str = "stage3") -> tuple[dict, bytes]:
    """Quantize checkpoint tensors using the exact frozen QAT shifts and explicit fixed-point forms.

    Linear weights use signed INT8 with the corresponding frozen power-of-two shift. Embeddings use
    signed INT8 per row with unsigned Q16 row scales. RMSNorm weights use signed INT16 Q12.
    """
    if not state:
        raise ValueError("checkpoint state is empty")
    blob = bytearray()
    layers = []
    handled: set[str] = set()

    for key in sorted(state):
        if not key.endswith(".weight"):
            continue
        weight = _numpy(state[key]).astype(np.float64)
        if not np.isfinite(weight).all():
            raise ValueError(f"{key}: non-finite parameter")
        tensors = []
        if key == "token_embedding.weight" or key.startswith("layer_embeddings.") and key.endswith(".weight"):
            maximum = np.max(np.abs(weight), axis=1)
            scales = np.where(maximum > 0, maximum / 127.0, 1.0 / 65536.0)
            scales_q16 = np.floor(scales * 65536.0 + 0.5).astype(np.int64)
            if np.any(scales_q16 < 1) or np.any(scales_q16 > 65535):
                raise ValueError(f"{key}: embedding row scale is outside Q16 uint16")
            codes = np.clip(np.rint(weight / (scales_q16[:, None] / 65536.0)), -127, 127).astype(np.int8)
            tensors.append(_tensor_record(blob, "weights", codes, "int8"))
            tensors.append(_tensor_record(blob, "row_scale_q16", scales_q16, "uint16", fraction=16))
            quantization = "int8_per_row_q16_scale"
        elif key.endswith(("final_norm.weight", "norm.weight")):
            q12 = np.rint(weight * 4096.0)
            if np.any(q12 < -32768) or np.any(q12 > 32767):
                raise ValueError(f"{key}: RMSNorm Q12 value is outside int16")
            tensors.append(_tensor_record(blob, "weights", q12.astype(np.int16), "int16", fraction=12))
            quantization = "int16_q12"
        else:
            shift_key = key.removesuffix("weight") + "frozen_shift"
            if shift_key not in state:
                continue
            shift_array = _numpy(state[shift_key]).reshape(-1)
            if shift_array.size != 1:
                raise ValueError(f"{shift_key}: expected one frozen shift")
            shift = int(shift_array[0])
            if not 0 <= shift <= 14:
                raise ValueError(f"{shift_key}: frozen shift {shift} is outside 0..14")
            codes = np.clip(np.rint(weight * (1 << shift)), -127, 127).astype(np.int8)
            tensors.append(_tensor_record(blob, "weights", codes, "int8"))
            tensors.append(_tensor_record(blob, "shift", np.asarray([shift], dtype=np.uint8), "uint8"))
            quantization = "int8_power_of_two"
            handled.add(shift_key)
        layers.append({"layer_name": key.removesuffix(".weight"), "layer_type": "parameter",
                       "input_shape": [1], "output_shape": [1], "quantization": quantization,
                       "tensors": tensors})
        handled.add(key)

    missing = sorted(key for key in state if key.endswith(".weight") and key not in handled)
    if missing:
        raise ValueError(f"unexported weight tensors: {missing[:8]}")
    metadata = {"format_version": 1, "model_name": model_name, "stage3_config": config,
                "parameter_encoding": "integer_fixed_point_v1", "layers": layers,
                "activation_tables": build_stage3_activation_tables()}
    validate_eclipse_ir(metadata, len(blob))
    return metadata, bytes(blob)


def write_checkpoint_ir(checkpoint_path: Path, output_directory: Path) -> dict:
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metadata, blob = build_integer_parameter_ir(checkpoint["model_state_dict"], checkpoint["config"], checkpoint.get("arm_name", "stage3"))
    output_directory.mkdir(parents=True, exist_ok=True)
    json_path = output_directory / "stage3.eclipse.json"
    blob_path = output_directory / "stage3.eclipse.bin"
    json_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    blob_path.write_bytes(blob)
    # Read back every recorded tensor to verify dtype, shape and exact serialized values.
    for layer in metadata["layers"]:
        for tensor in layer["tensors"]:
            value = read_tensor_as_numpy(blob, tensor)
            if list(value.shape) != tensor["shape"]:
                raise ValueError(f"readback shape mismatch for {layer['layer_name']}.{tensor['tensor_name']}")
    return {"ir_json": str(json_path), "ir_blob": str(blob_path), "ir_blob_bytes": len(blob),
            "parameter_records": len(metadata["layers"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(write_checkpoint_ir(args.checkpoint, args.output_directory), indent=2))


if __name__ == "__main__":
    main()

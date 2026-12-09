"""P5-T01.1: integer forms of the Stage 2 student's embedding and RMSNorm weights, and the IR validator's model-level tensors."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from reference.stage2_integer_forms import (
    dequantize_embedding_rows_from_int8_with_q16_scales,
    dequantize_norm_weight_from_int16_q12,
    quantize_embedding_rows_to_int8_with_q16_scales,
    quantize_norm_weight_to_int16_q12,
)
from reference.validate_eclipse_ir import validate_eclipse_ir

ARTIFACT_DIRECTORY = Path(__file__).resolve().parent.parent / "build/P5-T01.1"
TOKEN_EMBEDDING_ROWS = 1024
MODEL_DIMENSION = 256
NUMBER_OF_LAYERS = 6
BYTES_PER_EMBEDDING_ROW_INT8 = MODEL_DIMENSION
BYTES_PER_NORM_VECTOR_INT16 = 2 * MODEL_DIMENSION


def test_embedding_round_trip_error_is_below_one_code_step_of_each_row():
    generator = np.random.default_rng(11)
    weights = generator.normal(0, 0.05, size=(32, 256))
    codes, row_scale_q16 = quantize_embedding_rows_to_int8_with_q16_scales(weights)
    assert codes.dtype == np.int8 and row_scale_q16.dtype == np.int32
    assert codes.min() >= -127 and codes.max() <= 127
    readback = dequantize_embedding_rows_from_int8_with_q16_scales(codes, row_scale_q16)
    half_code_step_per_row = 0.5 * row_scale_q16 / 65536.0
    assert np.all(np.abs(readback - weights).max(axis=1) <= half_code_step_per_row + 1e-15)


def test_embedding_row_of_zeros_gets_zero_codes_and_a_valid_scale():
    weights = np.zeros((2, 8))
    weights[1] = [0.1, -0.2, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0]
    codes, row_scale_q16 = quantize_embedding_rows_to_int8_with_q16_scales(weights)
    assert np.all(codes[0] == 0)
    assert row_scale_q16[0] == 1
    assert codes[1][1] == -126  # 0.2 / (104 / 65536) = 126.15: the scale is rounded up, so no code is clipped
    assert codes[1][0] == 63  # 0.1 / (104 / 65536) = 63.07


def test_embedding_rejects_row_too_small_for_q16_scale():
    weights = np.full((1, 4), 1e-7)
    with pytest.raises(ValueError, match="too small for a Q16 row scale"):
        quantize_embedding_rows_to_int8_with_q16_scales(weights)


def test_embedding_rejects_one_dimensional_input():
    with pytest.raises(ValueError, match="must be 2-D"):
        quantize_embedding_rows_to_int8_with_q16_scales(np.zeros(8))


def test_embedding_dequantize_rejects_wrong_dtypes():
    with pytest.raises(ValueError, match="wrong dtypes"):
        dequantize_embedding_rows_from_int8_with_q16_scales(np.zeros((2, 4), dtype=np.int16),
                                                            np.ones(2, dtype=np.int32))


def test_norm_weights_round_trip_within_half_of_one_q12_step():
    generator = np.random.default_rng(5)
    weights = generator.uniform(-2.5, 2.5, size=256)
    q12_values = quantize_norm_weight_to_int16_q12(weights)
    assert q12_values.dtype == np.int16
    assert np.abs(dequantize_norm_weight_from_int16_q12(q12_values) - weights).max() <= 0.5 / 4096 + 1e-15


def test_norm_weight_outside_int16_q12_range_is_rejected():
    with pytest.raises(ValueError, match="outside int16"):
        quantize_norm_weight_to_int16_q12(np.array([9.0]))


def _tiny_model_level_metadata(blob_length_bytes: int):
    return {
        "format_version": 1,
        "model_name": "tensor_only",
        "layer_connection": "independent",
        "layers": [],
        "tensors": [{"tensor_name": "norm_q12", "dtype": "int16", "shape": [4],
                     "blob_offset_bytes": 0, "blob_length_bytes": 8, "fixed_point_fractional_bits": 12}],
    }


def test_validator_accepts_model_level_int16_tensor_and_rejects_length_mismatch():
    metadata = _tiny_model_level_metadata(8)
    metadata["layers"] = [{"layer_name": "placeholder", "layer_type": "dense_int8", "input_shape": [4],
                           "output_shape": [1], "tensors": [
                               {"tensor_name": "weights", "dtype": "int8", "shape": [1, 4],
                                "blob_offset_bytes": 8, "blob_length_bytes": 4}]}]
    validate_eclipse_ir(metadata, 12)
    broken = copy.deepcopy(metadata)
    broken["tensors"][0]["blob_length_bytes"] = 6
    with pytest.raises(ValueError, match="blob_length_bytes 6 != 8"):
        validate_eclipse_ir(broken, 12)


def test_validator_rejects_float_model_level_tensor():
    metadata = _tiny_model_level_metadata(16)
    metadata["tensors"][0]["dtype"] = "float32"
    metadata["layers"] = [{"layer_name": "placeholder", "layer_type": "dense_int8", "input_shape": [4],
                           "output_shape": [1], "tensors": [
                               {"tensor_name": "weights", "dtype": "int8", "shape": [1, 4],
                                "blob_offset_bytes": 8, "blob_length_bytes": 4}]}]
    with pytest.raises(ValueError, match="unsupported dtype 'float32'"):
        validate_eclipse_ir(metadata, 16)


@pytest.mark.skipif(not (ARTIFACT_DIRECTORY / "manifest.json").exists(),
                    reason="P5-T01.1 export not built yet (run compiler/export_ternary_student_into_eclipse_ir.py)")
def test_built_student_ir_integer_form_tensors_match_memory_budget_sizes():
    manifest = json.loads((ARTIFACT_DIRECTORY / "manifest.json").read_text())
    metadata = json.loads((ARTIFACT_DIRECTORY / manifest["ir_json"]).read_text())
    blob = (ARTIFACT_DIRECTORY / manifest["ir_blob"]).read_bytes()
    validate_eclipse_ir(metadata, len(blob))
    tensors = {tensor["tensor_name"]: tensor for tensor in metadata["tensors"]}
    assert tensors["tok_embeddings_int8"]["blob_length_bytes"] == TOKEN_EMBEDDING_ROWS * BYTES_PER_EMBEDDING_ROW_INT8
    assert tensors["tok_embeddings_row_scale_q16"]["blob_length_bytes"] == 4 * TOKEN_EMBEDDING_ROWS
    norm_names = [name for name in tensors if name.endswith("_q12")]
    assert len(norm_names) == 2 * NUMBER_OF_LAYERS + 1
    assert all(tensors[name]["blob_length_bytes"] == BYTES_PER_NORM_VECTOR_INT16 for name in norm_names)
    assert manifest["validation_loss_integer_forms_nats"] > 0

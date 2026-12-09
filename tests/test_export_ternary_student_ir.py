"""P4-T07: ternary g128 student export to ECLIPSE IR (synthetic matrices, plus the committed build artifact when present)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from compiler.export_ternary_student_into_eclipse_ir import (
    build_ternary_ir_from_named_matrices,
    dequantize_ir_layer_to_float64,
)
from reference.ternary_group_quantizer import quantize_weight_matrix_to_ternary_groups_numpy
from reference.ternary_packing import unpack_two_bit_slots_into_ternary_codes
from reference.validate_eclipse_ir import validate_eclipse_ir

ARTIFACT_DIRECTORY = Path(__file__).resolve().parent.parent / "build/P4-T07"
MODEL_NAME = "stage2_ternary_g128_student"


def _synthetic_named_matrices():
    generator = np.random.default_rng(3)
    return [
        ("layer0.wq", generator.normal(0, 0.05, size=(64, 256))),
        ("layer0.w2", generator.normal(0, 0.05, size=(32, 256))),
    ]


def test_synthetic_export_validates_and_dequantizes_to_codes_times_q88_scales():
    metadata, blob, statistics = build_ternary_ir_from_named_matrices(_synthetic_named_matrices(), "synthetic")
    validate_eclipse_ir(metadata, len(blob))
    for (layer_name, weights), layer in zip(_synthetic_named_matrices(), metadata["layers"]):
        codes, scales = quantize_weight_matrix_to_ternary_groups_numpy(weights, 128)
        scales_q88 = np.round(scales * 256) / 256
        expected = (codes.reshape(codes.shape[0], -1, 128) * scales_q88[:, :, None]).reshape(codes.shape)
        assert np.array_equal(dequantize_ir_layer_to_float64(blob, layer), expected), layer_name
    assert all(entry["maximum_relative_scale_error_q88"] < 0.5 for entry in statistics)


def test_export_rejects_input_size_not_multiple_of_group_size():
    with pytest.raises(ValueError, match="multiple of group_size"):
        build_ternary_ir_from_named_matrices([("bad", np.zeros((4, 100)))], "synthetic")


def test_export_rejects_scale_above_q88_range():
    weights = np.zeros((2, 128))
    weights[0, :] = 300.0
    with pytest.raises(ValueError, match="Q8.8 range"):
        build_ternary_ir_from_named_matrices([("big", weights)], "synthetic")


def test_export_rejects_scale_that_rounds_to_zero_in_q88():
    weights = np.zeros((1, 128))
    weights[0, 0] = 0.001
    with pytest.raises(ValueError, match="rounds to zero"):
        build_ternary_ir_from_named_matrices([("tiny", weights)], "synthetic")


def test_validator_rejects_ternary_layer_with_wrong_scale_shape():
    metadata, blob, _ = build_ternary_ir_from_named_matrices(_synthetic_named_matrices(), "synthetic")
    broken = json.loads(json.dumps(metadata))
    scales_tensor = broken["layers"][0]["tensors"][1]
    scales_tensor["shape"] = [64, 1]
    scales_tensor["blob_length_bytes"] = 128
    with pytest.raises(ValueError, match="scales shape"):
        validate_eclipse_ir(broken, len(blob))


@pytest.mark.skipif(not (ARTIFACT_DIRECTORY / f"{MODEL_NAME}.eclipse.json").exists(),
                    reason="P4-T07 export not built yet (run compiler/export_ternary_student_into_eclipse_ir.py)")
def test_committed_build_artifact_matches_manifest_and_validates():
    manifest = json.loads((ARTIFACT_DIRECTORY / "manifest.json").read_text())
    metadata = json.loads((ARTIFACT_DIRECTORY / manifest["ir_json"]).read_text())
    blob = (ARTIFACT_DIRECTORY / manifest["ir_blob"]).read_bytes()
    validate_eclipse_ir(metadata, len(blob))
    assert len(blob) == manifest["ir_blob_bytes"]
    assert hashlib.sha256(blob).hexdigest() == manifest["ir_blob_sha256"]
    first_layer = metadata["layers"][0]
    codes = unpack_two_bit_slots_into_ternary_codes(
        np.frombuffer(blob[first_layer["tensors"][0]["blob_offset_bytes"]:
                           first_layer["tensors"][0]["blob_offset_bytes"] + first_layer["tensors"][0]["blob_length_bytes"]],
                      dtype=np.uint8),
        256 * 256)
    assert set(np.unique(codes).tolist()) <= {-1, 0, 1}
    assert manifest["validation_loss_float_scales_nats"] == pytest.approx(1.530352, abs=1e-4)

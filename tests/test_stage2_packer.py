"""P5-T01.4.1: the Stage 2 AppVar packer reproduces every IR byte at the offsets written in its manifest and header.

Skipped when the P5-T01.1 IR or the P5-T01.4 packed output is not built. Labels: host-int.
"""

import json
from pathlib import Path

import pytest

from reference.integer_llama_reference import build_exponent_table_q16, build_rope_tables_q16, build_sigmoid_table_q16
from reference.stage2_ternary_llama_reference import STAGE2_MODEL_ARGUMENTS, Stage2Config
from reference.validate_eclipse_ir import load_validated_eclipse_ir

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
IR_JSON_PATH = REPOSITORY_ROOT / "build/P5-T01.1/stage2_ternary_g128_student.eclipse.json"
IR_BLOB_PATH = REPOSITORY_ROOT / "build/P5-T01.1/stage2_ternary_g128_student.eclipse.bin"
PACKED_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.4"
HEADER_PATH = REPOSITORY_ROOT / "calc/infer_stage2_forward/src/stage2_weight_layout.h"
BUDGET_ARCHIVE_BYTES = 1_341_952  # docs/stage2_memory_budget.md, section 1, with tables
TERNARY_SLOT_NAMES = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")

pytestmark = pytest.mark.skipif(not (IR_JSON_PATH.exists() and (PACKED_DIRECTORY / "manifest.json").exists()),
                                reason="P5-T01.1 IR or P5-T01.4 packed AppVars not built")


def _payload(name: str) -> bytes:
    return (PACKED_DIRECTORY / f"{name}.bin").read_bytes()


def _tensor_bytes(blob: bytes, tensor: dict) -> bytes:
    return blob[tensor["blob_offset_bytes"]:tensor["blob_offset_bytes"] + tensor["blob_length_bytes"]]


def _header_scale_offsets() -> list[int]:
    text = HEADER_PATH.read_text()
    block = text.split("stage2_matrix_scale_offset_bytes[STAGE2_MATRIX_APPVAR_COUNT] = {")[1].split("};")[0]
    return [int(value.strip().rstrip(",")) for value in block.strip().splitlines()]


def test_packed_archive_has_53_appvars_within_budget():
    manifest = json.loads((PACKED_DIRECTORY / "manifest.json").read_text())
    assert manifest["appvar_count"] == 53
    assert all(len(name) <= 8 for name in manifest["appvars"])
    assert manifest["total_payload_bytes"] == BUDGET_ARCHIVE_BYTES + 4 * 53  # 4-byte magic per AppVar
    assert all(entry["bytes"] <= 65512 for entry in manifest["appvars"].values())


def test_every_matrix_weight_and_scale_byte_is_the_ir_tensor_at_the_header_offset():
    metadata, blob = load_validated_eclipse_ir(IR_JSON_PATH, IR_BLOB_PATH)
    layers = {layer["layer_name"]: layer for layer in metadata["layers"]}
    scale_offsets = _header_scale_offsets()
    assert len(scale_offsets) == 42
    for layer_index in range(6):
        for slot_index, slot_name in enumerate(TERNARY_SLOT_NAMES):
            index = 7 * layer_index + slot_index
            payload = _payload(f"ECSW{index:02d}")
            tensors = {tensor["tensor_name"]: tensor for tensor in layers[f"layer{layer_index}.{slot_name}"]["tensors"]}
            weights = _tensor_bytes(blob, tensors["weights"])
            scales = _tensor_bytes(blob, tensors["scales"])
            assert payload[:4] == b"S2MT"
            assert payload[4:4 + len(weights)] == weights, f"ECSW{index:02d} weights"
            assert payload[scale_offsets[index]:scale_offsets[index] + len(scales)] == scales, f"ECSW{index:02d} scales"
            assert scale_offsets[index] % 4 == 0


def test_embedding_norms_rope_and_tables_are_the_ir_bytes():
    metadata, blob = load_validated_eclipse_ir(IR_JSON_PATH, IR_BLOB_PATH)
    tensors = {tensor["tensor_name"]: tensor for tensor in metadata["tensors"]}
    codes = _tensor_bytes(blob, tensors["tok_embeddings_int8"])
    scales = _tensor_bytes(blob, tensors["tok_embeddings_row_scale_q16"])
    for chunk in range(8):
        payload = _payload(f"ECSE{chunk}")
        assert payload[4:4 + 128 * 256] == codes[chunk * 128 * 256:(chunk + 1) * 128 * 256]
        assert payload[4 + 128 * 256:4 + 128 * 256 + 512] == scales[chunk * 512:(chunk + 1) * 512]
    norms = _payload("ECSN")
    expected_norm_order = []
    for layer_index in range(6):
        expected_norm_order += [f"layer{layer_index}.attention_norm_q12", f"layer{layer_index}.ffn_norm_q12"]
    expected_norm_order.append("norm_q12")
    for position, tensor_name in enumerate(expected_norm_order):
        assert norms[4 + 512 * position:4 + 512 * (position + 1)] == _tensor_bytes(blob, tensors[tensor_name]), tensor_name
    tables = _payload("ECST")
    assert tables[4:4 + 4096] == build_exponent_table_q16().astype("<i4").tobytes()
    assert tables[4 + 4096:4 + 8192] == build_sigmoid_table_q16().astype("<i4").tobytes()
    cos_table, sin_table = build_rope_tables_q16(Stage2Config(**STAGE2_MODEL_ARGUMENTS), 128)
    rope = _payload("ECSR")
    assert rope[4:4 + 8192] == cos_table.astype("<i4").tobytes()
    assert rope[4 + 8192:4 + 16384] == sin_table.astype("<i4").tobytes()

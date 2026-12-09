"""P5-T01.3.1: Stage 2 op vectors (golden/stage2_ops) are self-consistent, reproduce from the golden files alone,
and change their hashes when an input changes."""

import json
from pathlib import Path

import numpy as np
import pytest

from reference.fnv1a_32 import fnv1a_32
from reference.integer_llama_reference import (
    build_exponent_table_q16,
    build_sigmoid_table_q16,
    rmsnorm_q16,
    silu_q16,
    softmax_q16,
)
from reference.stage2_ternary_llama_reference import (
    make_ternary_linear_layer,
    rotate_pairs_q16,
    run_ternary_linear_with_group_scales_q16,
)
from reference.ternary_packing import unpack_two_bit_slots_into_ternary_codes

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
OP_DIRECTORY = REPOSITORY_ROOT / "golden/stage2_ops"
IR_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.1"
W1_OUTPUT_SIZE, W1_INPUT_SIZE = 640, 256


def _read(name: str) -> bytes:
    return (OP_DIRECTORY / name).read_bytes()


def _int32(name: str) -> np.ndarray:
    return np.frombuffer(_read(name), dtype="<i4").astype(np.int64)


def _w1_layer_from_golden_files(weight_bytes: bytes | None = None):
    packed = np.frombuffer(weight_bytes or _read("lut_w1_layer0_weights_packed_2bit.bin"), dtype=np.uint8)
    codes = unpack_two_bit_slots_into_ternary_codes(packed, W1_OUTPUT_SIZE * W1_INPUT_SIZE)
    scales = np.frombuffer(_read("lut_w1_layer0_group_scales_q88_uint16.bin"), dtype="<u2").astype(np.int64)
    return make_ternary_linear_layer(codes.reshape(W1_OUTPUT_SIZE, W1_INPUT_SIZE).astype(np.int64),
                                     scales.reshape(W1_OUTPUT_SIZE, W1_INPUT_SIZE // 128))


def test_manifest_hashes_match_files_on_disk():
    manifest = json.loads((OP_DIRECTORY / "manifest.json").read_text())
    assert len(manifest["files"]) == 17
    for file_name, entry in manifest["files"].items():
        data = _read(file_name)
        assert len(data) == entry["bytes"], file_name
        assert fnv1a_32(data) == entry["fnv1a32"], file_name


def test_rmsnorm_vector_reproduces_from_golden_files():
    weight_q12 = np.frombuffer(_read("rmsnorm_weight_ffn_layer0_q12_int16.bin"), dtype="<i2").astype(np.int64)
    output = rmsnorm_q16(_int32("rmsnorm_input_embedding_bos_q16_int32.bin"), weight_q12)
    assert np.array_equal(output, _int32("rmsnorm_expected_output_q16_int32.bin"))


def test_lut_w1_vector_reproduces_from_golden_weight_files():
    layer = _w1_layer_from_golden_files()
    output = run_ternary_linear_with_group_scales_q16(_int32("rmsnorm_expected_output_q16_int32.bin"), layer)
    assert np.array_equal(output, _int32("lut_w1_layer0_expected_output_q16_int32.bin"))


def test_rope_softmax_and_silu_vectors_reproduce_from_golden_files():
    cos_row = _int32("rope_cos_row_position5_q16_int32.bin")
    sin_row = _int32("rope_sin_row_position5_q16_int32.bin")
    rope_out = rotate_pairs_q16(_int32("rope_input_wq_layer0_q16_int32.bin"), cos_row, sin_row, 32)
    assert np.array_equal(rope_out, _int32("rope_expected_output_q16_int32.bin"))

    exponent_table = np.frombuffer(_read("softmax_exponent_table_q16_int32.bin"), dtype="<i4").astype(np.int64)
    assert np.array_equal(exponent_table, build_exponent_table_q16())
    softmax_out = softmax_q16(_int32("softmax_input_w1_first128_q16_int32.bin"), exponent_table)
    assert np.array_equal(softmax_out, _int32("softmax_expected_output_q16_int32.bin"))

    sigmoid_table = np.frombuffer(_read("silu_sigmoid_table_q16_int32.bin"), dtype="<i4").astype(np.int64)
    assert np.array_equal(sigmoid_table, build_sigmoid_table_q16())
    gate = _int32("silu_input_gate_w1_q16_int32.bin")
    up = _int32("silu_input_up_w3_q16_int32.bin")
    assert np.array_equal((silu_q16(gate, sigmoid_table) * up) >> 16, _int32("silu_expected_output_q16_int32.bin"))


def test_changed_rmsnorm_input_changes_output_hash():
    weight_q12 = np.frombuffer(_read("rmsnorm_weight_ffn_layer0_q12_int16.bin"), dtype="<i2").astype(np.int64)
    changed_input = bytearray(_read("rmsnorm_input_embedding_bos_q16_int32.bin"))
    changed_input[0] ^= 0x01
    changed_output = rmsnorm_q16(np.frombuffer(bytes(changed_input), dtype="<i4").astype(np.int64), weight_q12)
    assert fnv1a_32(changed_output.astype("<i4").tobytes()) != fnv1a_32(_read("rmsnorm_expected_output_q16_int32.bin"))


def test_one_flipped_ternary_code_changes_lut_w1_output_hash():
    packed = bytearray(_read("lut_w1_layer0_weights_packed_2bit.bin"))
    packed[0] ^= 0b01  # flips the 2-bit code of the first weight (0 <-> +1 in the low slot)
    layer = _w1_layer_from_golden_files(bytes(packed))
    output = run_ternary_linear_with_group_scales_q16(_int32("rmsnorm_expected_output_q16_int32.bin"), layer)
    assert fnv1a_32(output.astype("<i4").tobytes()) != fnv1a_32(_read("lut_w1_layer0_expected_output_q16_int32.bin"))


@pytest.mark.skipif(not (IR_DIRECTORY / "manifest.json").exists(), reason="P5-T01.1 IR not built")
def test_regenerated_vectors_equal_committed_files(tmp_path):
    from compiler.write_stage2_op_vectors import build_op_vectors
    payloads, _ = build_op_vectors(REPOSITORY_ROOT / "build/P5-T01.1/stage2_ternary_g128_student.eclipse.json",
                                   REPOSITORY_ROOT / "build/P5-T01.1/stage2_ternary_g128_student.eclipse.bin")
    for file_name, data in payloads.items():
        assert data == _read(file_name), file_name

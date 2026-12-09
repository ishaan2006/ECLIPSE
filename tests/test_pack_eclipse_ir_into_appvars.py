"""P3-T05.4.3 host checks for compiler/pack_eclipse_ir_into_appvars.py (no calculator, no emulator).

The real-IR checks skip when build/ir is missing (run the converter first, see the packer docstring).
"""

import json
from pathlib import Path

import pytest

from compiler.pack_eclipse_ir_into_appvars import (
    DEFAULT_HEADER_PATH,
    DEFAULT_IR_DIRECTORY,
    MODEL_NAME,
    load_flat_eclipse_ir,
    pack_tensors_into_appvar_chunks,
    write_generated_c_header,
)
from tools.calculator_appvar_io import MAXIMUM_APPVAR_PAYLOAD_BYTES

REAL_IR_PRESENT = (DEFAULT_IR_DIRECTORY / f"{MODEL_NAME}.eclipse.json").is_file()


def make_synthetic_ir(tmp_path, tensor_byte_lengths):
    blob = bytearray()
    records = []
    for index, length in enumerate(tensor_byte_lengths):
        records.append({"tensor_name": f"t{index}.weights", "dtype": "int8", "shape": [length],
                        "blob_offset_bytes": len(blob), "blob_length_bytes": length, "fixed_point_fractional_bits": 0})
        blob += bytes([index % 256]) * length
    metadata = {"format_version": 1, "config": {"dim": 64, "hidden_dim": 172, "n_layers": 1, "n_heads": 8,
                                                "n_kv_heads": 4, "vocab_size": 512, "seq_len": 64},
                "tensors": records}
    (tmp_path / f"{MODEL_NAME}.eclipse.json").write_text(json.dumps(metadata))
    (tmp_path / f"{MODEL_NAME}.eclipse.bin").write_bytes(bytes(blob))
    return metadata, bytes(blob)


def test_synthetic_tensors_never_straddle_appvars(tmp_path):
    metadata, blob = make_synthetic_ir(tmp_path, [40000, 40000, 30000, 5000])
    chunks, locations = pack_tensors_into_appvar_chunks(metadata["tensors"], blob)
    assert len(chunks) == 3
    for tensor in metadata["tensors"]:
        chunk_index, offset, length = locations[tensor["tensor_name"]]
        start = tensor["blob_offset_bytes"]
        assert chunks[chunk_index][offset:offset + length] == blob[start:start + length]
    assert all(len(chunk) <= MAXIMUM_APPVAR_PAYLOAD_BYTES for chunk in chunks)


def test_oversized_tensor_is_rejected(tmp_path):
    metadata, blob = make_synthetic_ir(tmp_path, [MAXIMUM_APPVAR_PAYLOAD_BYTES])
    with pytest.raises(ValueError, match="does not fit"):
        pack_tensors_into_appvar_chunks(metadata["tensors"], blob)


def test_loader_rejects_length_that_disagrees_with_shape(tmp_path):
    metadata, _ = make_synthetic_ir(tmp_path, [100])
    metadata["tensors"][0]["blob_length_bytes"] = 99
    (tmp_path / f"{MODEL_NAME}.eclipse.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="shape product"):
        load_flat_eclipse_ir(tmp_path)


@pytest.mark.skipif(not REAL_IR_PRESENT, reason="run compiler/convert_llama2c_checkpoint_to_eclipse_ir.py first")
def test_real_stories260k_tensors_round_trip_byte_exact():
    metadata, blob = load_flat_eclipse_ir(DEFAULT_IR_DIRECTORY)
    chunks, locations = pack_tensors_into_appvar_chunks(metadata["tensors"], blob)
    assert len(locations) == len(metadata["tensors"]) == 83
    assert len(chunks) == 5
    for index, chunk in enumerate(chunks):
        assert chunk[:3] == b"LLW" and chunk[3] == ord("0") + index
        assert len(chunk) <= MAXIMUM_APPVAR_PAYLOAD_BYTES
    for tensor in metadata["tensors"]:
        chunk_index, offset, length = locations[tensor["tensor_name"]]
        start = tensor["blob_offset_bytes"]
        assert chunks[chunk_index][offset:offset + length] == blob[start:start + length], tensor["tensor_name"]


@pytest.mark.skipif(not REAL_IR_PRESENT, reason="run compiler/convert_llama2c_checkpoint_to_eclipse_ir.py first")
def test_committed_layout_header_matches_regeneration(tmp_path):
    metadata, blob = load_flat_eclipse_ir(DEFAULT_IR_DIRECTORY)
    chunks, locations = pack_tensors_into_appvar_chunks(metadata["tensors"], blob)
    regenerated = tmp_path / "llama_weight_layout.h"
    write_generated_c_header(regenerated, metadata, locations, len(chunks))
    assert regenerated.read_text() == Path(DEFAULT_HEADER_PATH).read_text(), "rerun the packer and commit the header"

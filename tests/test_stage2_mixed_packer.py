"""P4-T11.4.2 (P4-T11.5.3): the mixed Stage 2 AppVars decode back to the requantized INT8 layers and fit the CEmu sector limit."""

import numpy as np
import pytest

from compiler.pack_stage2_ir_into_appvars import IR_BLOB_PATH, IR_JSON_PATH
from compiler.pack_stage2_mixed_into_appvars import (
    CALCULATOR_APPVAR_HEADER_BYTES,
    INT8_CHUNK_MAGIC,
    build_stage2_mixed_appvars,
)
from compiler.write_stage2_mixed_golden_vectors import SELECTION_PATH, read_int8_matrix_names_from_selection
from reference.stage2_ternary_llama_reference import (
    load_stage2_mixed_integer_llama_from_eclipse_ir,
)
from tools.archive_sector_model import USABLE_SECTORS_IN_CEMU_STANDIN_ROM, count_sectors_next_fit
from tools.calculator_appvar_io import MAXIMUM_APPVAR_PAYLOAD_BYTES

_CACHE = {}


def _build():
    if not IR_JSON_PATH.is_file() or not IR_BLOB_PATH.is_file():
        pytest.skip("needs Stage 2 IR files")
    if "build" not in _CACHE:
        names = read_int8_matrix_names_from_selection(SELECTION_PATH)
        _CACHE["build"] = build_stage2_mixed_appvars(names) + (names,)
    return _CACHE["build"]


def test_every_appvar_fits_and_the_set_packs_into_the_cemu_sector_limit():
    appvars, _, _ = _build()
    assert all(len(payload) <= MAXIMUM_APPVAR_PAYLOAD_BYTES for payload in appvars.values())
    sectors = count_sectors_next_fit([len(appvars[name]) + CALCULATOR_APPVAR_HEADER_BYTES for name in sorted(appvars)])
    assert sectors <= USABLE_SECTORS_IN_CEMU_STANDIN_ROM


def test_removed_ternary_matrices_have_no_appvar_and_every_chunk_has_the_magic():
    appvars, layout, _ = _build()
    for entry in layout["int8_matrices"]:
        assert entry["matrix_name"] not in appvars
        for chunk in entry["chunks"]:
            assert appvars[chunk["appvar_name"]].startswith(INT8_CHUNK_MAGIC)
    assert len(layout["int8_matrices"]) == 18  # E027 selection


def test_int8_chunks_decode_to_the_requantized_layers_bit_exactly():
    appvars, layout, names = _build()
    model = load_stage2_mixed_integer_llama_from_eclipse_ir(IR_JSON_PATH, IR_BLOB_PATH, names)
    for entry in layout["int8_matrices"]:
        layer_index, slot_name = entry["matrix_name"].removeprefix("layer").split("_")
        expected = model.int8_row_scale_layers[(int(layer_index), slot_name)]
        for chunk in entry["chunks"]:
            payload = appvars[chunk["appvar_name"]]
            rows, first_row, input_features = chunk["rows"], chunk["first_output_row"], entry["input_features"]
            codes = np.frombuffer(payload, dtype="u1", count=rows * input_features,
                                  offset=chunk["codes_offset_bytes"]).reshape(rows, input_features).astype(np.int64)
            scales = np.frombuffer(payload, dtype="<u4", count=rows, offset=chunk["scales_offset_bytes"])
            sums = np.frombuffer(payload, dtype="<i4", count=rows, offset=chunk["sums_offset_bytes"])
            assert np.array_equal(codes - 128, expected.codes_out_by_in[first_row:first_row + rows])
            assert np.array_equal(scales.astype(np.int64), expected.row_scale_q24[first_row:first_row + rows])
            assert np.array_equal(sums.astype(np.int64), expected.row_code_sum[first_row:first_row + rows])
            assert np.array_equal(sums.astype(np.int64), (codes - 128).sum(axis=1))

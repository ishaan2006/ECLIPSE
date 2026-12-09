"""P4-T11.4.2: pack the E024 mixed Stage 2 student into archived AppVars and count the archive bytes. Host only.

Starts from the all-ternary packing (compiler/pack_stage2_ir_into_appvars.py). The 31 matrices named in the E024
selection are removed from the ternary ECSW set and written as row-chunked INT8 row-scale matrices instead:
  ECI<mm><c>   one AppVar per row chunk of matrix index mm = 7 * layer + slot (c = chunk index, 0..9)
               magic "S2I8", then codes uint8 (code + 128) row-major, then row scales uint32 LE Q24, then row code
               sums int32 LE. The chunk row count keeps every AppVar at or below MAXIMUM_APPVAR_PAYLOAD_BYTES.
Everything else (LUT matrices ECSW, ECSE, ECSN, ECSR, ECST) is unchanged.
Outputs: build/P4-T11.4.2/*.8xv and build/P4-T11.4.2/manifest.json (archive bytes, budget check).
Run from the repository root:
    PYTHONPATH=$PWD .venv/bin/python compiler/pack_stage2_mixed_into_appvars.py
"""

import json
import math
from pathlib import Path

from compiler.pack_stage2_ir_into_appvars import IR_BLOB_PATH, IR_JSON_PATH, TERNARY_SLOT_NAMES, build_stage2_appvars
from compiler.write_stage2_mixed_golden_vectors import SELECTION_PATH, read_int8_matrix_names_from_selection
from reference.fnv1a_32 import fnv1a_32
from reference.stage2_ternary_llama_reference import (
    STAGE2_MODEL_ARGUMENTS,
    Stage2Config,
    load_stage2_mixed_integer_llama_from_eclipse_ir,
)
from tools.archive_sector_model import USABLE_SECTORS_IN_CEMU_STANDIN_ROM, count_sectors_next_fit
from tools.calculator_appvar_io import MAXIMUM_APPVAR_PAYLOAD_BYTES, convert_raw_bytes_to_archived_appvar

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/P4-T11.5.3"
MIXED_LAYOUT_HEADER_PATH = REPOSITORY_ROOT / "calc/infer_stage2_mixed_forward/src/stage2_mixed_layout.h"
INT8_CHUNK_MAGIC = b"S2I8"
MAXIMUM_CHUNKS_PER_MATRIX = 10
ZERO_POINT_FOR_STORED_CODES = 128
ROW_SCALE_BYTES = 4
ROW_CODE_SUM_BYTES = 4
CALCULATOR_APPVAR_HEADER_BYTES = 76  # measured: .8xv minus .bin (build/P4-T11.4.2/ECI000)


def int8_chunk_name(matrix_index: int, chunk_index: int) -> str:
    if chunk_index >= MAXIMUM_CHUNKS_PER_MATRIX:
        raise ValueError(f"chunk index {chunk_index} exceeds {MAXIMUM_CHUNKS_PER_MATRIX - 1}")
    name = f"ECI{matrix_index:02d}{chunk_index}"
    if len(name) > 8:
        raise ValueError(f"AppVar name {name!r} is longer than 8 characters")
    return name


def rows_per_int8_chunk(input_features: int, output_features: int) -> int:
    """Smallest chunk count whose chunks fit the AppVar payload, then the balanced row count per chunk."""
    row_bytes = input_features + ROW_SCALE_BYTES + ROW_CODE_SUM_BYTES
    maximum_rows = (MAXIMUM_APPVAR_PAYLOAD_BYTES - len(INT8_CHUNK_MAGIC)) // row_bytes
    chunk_count = math.ceil(output_features / maximum_rows)
    return math.ceil(output_features / chunk_count)


def pack_int8_matrix_into_chunks(int8_layer, matrix_index: int) -> tuple[dict, dict]:
    """Returns (AppVar name -> payload bytes, layout entry for this matrix)."""
    output_features, input_features = int8_layer.codes_out_by_in.shape
    rows_per_chunk = rows_per_int8_chunk(input_features, output_features)
    appvars, chunk_entries = {}, []
    for chunk_index, first_row in enumerate(range(0, output_features, rows_per_chunk)):
        rows = min(rows_per_chunk, output_features - first_row)
        codes = (int8_layer.codes_out_by_in[first_row:first_row + rows] + ZERO_POINT_FOR_STORED_CODES).astype("u1")
        scales = int8_layer.row_scale_q24[first_row:first_row + rows].astype("<u4")
        sums = int8_layer.row_code_sum[first_row:first_row + rows].astype("<i4")
        codes_bytes, scales_bytes, sums_bytes = codes.tobytes(), scales.tobytes(), sums.tobytes()
        payload = INT8_CHUNK_MAGIC + codes_bytes + scales_bytes + sums_bytes
        if len(payload) > MAXIMUM_APPVAR_PAYLOAD_BYTES:
            raise ValueError(f"INT8 chunk of {len(payload)} bytes exceeds {MAXIMUM_APPVAR_PAYLOAD_BYTES}")
        name = int8_chunk_name(matrix_index, chunk_index)
        appvars[name] = payload
        chunk_entries.append({
            "appvar_name": name, "first_output_row": first_row, "rows": rows,
            "codes_offset_bytes": len(INT8_CHUNK_MAGIC),
            "scales_offset_bytes": len(INT8_CHUNK_MAGIC) + len(codes_bytes),
            "sums_offset_bytes": len(INT8_CHUNK_MAGIC) + len(codes_bytes) + len(scales_bytes),
            "payload_bytes": len(payload),
        })
    return appvars, {"matrix_index": matrix_index, "input_features": input_features,
                     "output_features": output_features, "chunks": chunk_entries}


def build_stage2_mixed_appvars(int8_matrix_names: list[str]) -> tuple[dict, dict]:
    """Returns (AppVar name -> payload bytes, layout dict). FAIL_FAST on any name outside the ternary matrix set."""
    config = Stage2Config(**STAGE2_MODEL_ARGUMENTS)
    model = load_stage2_mixed_integer_llama_from_eclipse_ir(IR_JSON_PATH, IR_BLOB_PATH, int8_matrix_names)
    appvars, layout = build_stage2_appvars(config)
    int8_entries = []
    for layer_index, slot_name in sorted(model.int8_row_scale_layers):
        matrix_index = 7 * layer_index + TERNARY_SLOT_NAMES.index(slot_name)
        ternary_name = layout["matrix_names"][matrix_index]
        if ternary_name not in appvars:
            raise ValueError(f"ternary AppVar {ternary_name} is missing; cannot remove it")
        del appvars[ternary_name]
        chunk_appvars, entry = pack_int8_matrix_into_chunks(model.int8_row_scale_layers[(layer_index, slot_name)],
                                                            matrix_index)
        appvars.update(chunk_appvars)
        entry["matrix_name"] = f"layer{layer_index}_{slot_name}"
        int8_entries.append(entry)
    for entry in int8_entries:
        layer_text, slot_name = entry["matrix_name"].removeprefix("layer").split("_")
        entry["matrix_index"] = 7 * int(layer_text) + TERNARY_SLOT_NAMES.index(slot_name)
    layout["int8_matrices"] = int8_entries
    layout["ternary_matrix_appvars_removed"] = len(int8_entries)
    return appvars, layout


def write_mixed_layout_header(path: Path, layout: dict) -> None:
    """Generated C table for program S2MIX: rows per INT8 chunk and the chunk AppVar names, per matrix index."""
    matrix_count = len(layout["matrix_names"])
    rows_per_chunk = [0] * matrix_count
    first_chunk = [0] * matrix_count
    chunk_names: list[str] = []
    for entry in layout["int8_matrices"]:
        index = entry["matrix_index"]
        rows_per_chunk[index] = entry["chunks"][0]["rows"]
        first_chunk[index] = len(chunk_names)
        chunk_names.extend(chunk["appvar_name"] for chunk in entry["chunks"])
    rows_text = ", ".join(str(value) for value in rows_per_chunk)
    first_text = ", ".join(str(value) for value in first_chunk)
    names_text = ", ".join(f'"{name}"' for name in chunk_names)
    lines = [
        "/* GENERATED by compiler/pack_stage2_mixed_into_appvars.py (P4-T11.5.3). Do not edit. */",
        f"#define MIX_MATRIX_COUNT {matrix_count}",
        f"#define MIX_INT8_CHUNK_COUNT {len(chunk_names)}",
        "/* rows per INT8 chunk; 0 means the matrix is ternary LUT and uses its ECSW AppVar */",
        f"static const unsigned int mix_matrix_rows_per_int8_chunk[MIX_MATRIX_COUNT] = {{{rows_text}}};",
        f"static const unsigned int mix_matrix_first_int8_chunk[MIX_MATRIX_COUNT] = {{{first_text}}};",
        f"static const char *const mix_int8_chunk_appvar_names[MIX_INT8_CHUNK_COUNT] = {{{names_text}}};",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main() -> None:
    int8_matrix_names = read_int8_matrix_names_from_selection(SELECTION_PATH)
    appvars, layout = build_stage2_mixed_appvars(int8_matrix_names)
    total_payload_bytes = sum(len(payload) for payload in appvars.values())
    sectors_used = count_sectors_next_fit([len(appvars[name]) + CALCULATOR_APPVAR_HEADER_BYTES for name in sorted(appvars)])
    if sectors_used > USABLE_SECTORS_IN_CEMU_STANDIN_ROM:
        raise ValueError(f"packed set needs {sectors_used} archive sectors; the CEmu limit is {USABLE_SECTORS_IN_CEMU_STANDIN_ROM}")
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    manifest = {"appvar_count": len(appvars), "total_payload_bytes": total_payload_bytes,
                "usable_archive_sectors_cemu_standin_rom": USABLE_SECTORS_IN_CEMU_STANDIN_ROM, "sectors_used": sectors_used,
                "appvars": {}, "layout": layout}
    for name, payload in appvars.items():
        convert_raw_bytes_to_archived_appvar(payload, name, OUTPUT_DIRECTORY)
        manifest["appvars"][name] = {"bytes": len(payload), "fnv1a32": fnv1a_32(payload)}
    (OUTPUT_DIRECTORY / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    write_mixed_layout_header(MIXED_LAYOUT_HEADER_PATH, layout)
    print(json.dumps({"appvar_count": len(appvars), "total_payload_bytes": total_payload_bytes,
                      "sectors_used": sectors_used}))


if __name__ == "__main__":
    main()

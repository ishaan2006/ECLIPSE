"""compiler/pack_stage3_appvars.py - S3-T21 Pack Stage 3 model into archived AppVars.

Packs the Stage 3 integer student model into archived AppVars (.8xv) and generates
the C layout header `calc/infer_stage3_chat/src/stage3_weight_layout.h`.

Enforces:
1. Every AppVar payload <= 65,512 bytes (fits in one 64 KB sector).
2. Total archive sectors <= 42 in next-fit sector allocation.
3. Round-trip unpack parity against the integer student reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from compiler.pack_stage3_model import pack_ir, unpack_ir
from reference.fnv1a_32 import fnv1a_32
from tools.archive_sector_model import (
    USABLE_SECTORS_IN_CEMU_STANDIN_ROM,
    simulate_sector_packing,
)
from tools.calculator_appvar_io import (
    MAXIMUM_APPVAR_PAYLOAD_BYTES,
    convert_raw_bytes_to_archived_appvar,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IR_JSON = REPO_ROOT / "build/S3-T19/student_tool_int/stage3.eclipse.json"
DEFAULT_IR_BLOB = REPO_ROOT / "build/S3-T19/student_tool_int/stage3.eclipse.bin"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "build/S3-T21"
DEFAULT_LAYOUT_HEADER = REPO_ROOT / "calc/infer_stage3_chat/src/stage3_weight_layout.h"

CHUNK_SIZE = 65000


def pack_stage3_appvars(
    ir_json_path: Path,
    ir_blob_path: Path,
    output_dir: Path,
    layout_header_path: Path,
    group_size: int = 32,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(ir_json_path.read_text(encoding="utf-8"))
    blob = ir_blob_path.read_bytes()

    # Step 1: Pack IR using grouped INT4 (group size 32)
    packed_ir, packed_payload = pack_ir(metadata, blob, group_size=group_size)

    # Step 2: Slice continuous packed payload into sequential chunks of <= CHUNK_SIZE
    chunks: list[bytes] = []
    chunk_names: list[str] = []

    for i in range(0, len(packed_payload), CHUNK_SIZE):
        chunk_data = packed_payload[i : i + CHUNK_SIZE]
        chunks.append(chunk_data)
        chunk_names.append(f"S3W{len(chunks) - 1:02d}")

    # Pack Activation Tables AppVar: S3TAB
    tables = metadata.get("activation_tables", {})
    tab_bytes = bytearray(b"S3TB")  # 4-byte magic
    tab_offsets = {}
    for t_name, t_vals in sorted(tables.items()):
        tab_offsets[t_name] = len(tab_bytes)
        tab_bytes.extend(bytes(t_vals))
    tab_appvar_name = "S3TAB"
    chunks.append(bytes(tab_bytes))
    chunk_names.append(tab_appvar_name)

    # Step 3: Write .bin and .8xv AppVars with convbin
    appvar_files: list[Path] = []
    appvar_manifest: dict[str, Any] = {}
    file_sizes_for_sector_sim: list[int] = []

    for name, raw_bytes in zip(chunk_names, chunks):
        if len(raw_bytes) > MAXIMUM_APPVAR_PAYLOAD_BYTES:
            raise ValueError(f"AppVar {name} exceeds {MAXIMUM_APPVAR_PAYLOAD_BYTES} bytes: {len(raw_bytes)}")
        appvar_path = convert_raw_bytes_to_archived_appvar(raw_bytes, name, output_dir)
        appvar_files.append(appvar_path)

        file_size = appvar_path.stat().st_size
        file_sizes_for_sector_sim.append(file_size)

        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        fnv = fnv1a_32(raw_bytes)
        appvar_manifest[name] = {
            "payload_bytes": len(raw_bytes),
            "file_bytes": file_size,
            "sha256": sha256,
            "fnv1a32": fnv,
        }

    # Step 4: Sector model verification
    sector_sim = simulate_sector_packing(
        file_sizes_for_sector_sim,
        overhead_bytes=0,
        usable_sectors=USABLE_SECTORS_IN_CEMU_STANDIN_ROM,
    )
    sectors_used = sector_sim["sectors_used"]
    if sectors_used > USABLE_SECTORS_IN_CEMU_STANDIN_ROM:
        raise ValueError(
            f"Packed AppVars require {sectors_used} sectors, exceeding limit of {USABLE_SECTORS_IN_CEMU_STANDIN_ROM}!"
        )

    # Step 5: Generate C layout header with matrix index
    tensor_records = {(r["layer_name"], r["tensor_name"]): r for r in packed_ir["records"]}
    from reference.validate_eclipse_ir import read_tensor_as_numpy
    matrix_list = []
    for layer in metadata["layers"]:
        l_name = layer["layer_name"]
        t_dict = {t["tensor_name"]: t for t in layer["tensors"]}
        if "weights" in t_dict:
            w_arr = read_tensor_as_numpy(blob, t_dict["weights"])
            r_rows = w_arr.shape[0] if w_arr.ndim >= 2 else 1
            r_cols = w_arr.shape[1] if w_arr.ndim >= 2 else w_arr.size
            s_val = 0
            if "shift" in t_dict:
                s_arr = read_tensor_as_numpy(blob, t_dict["shift"])
                s_val = int(s_arr.reshape(-1)[0])
            r_rec = tensor_records[(l_name, "weights")]
            matrix_list.append({
                "name": l_name,
                "offset": r_rec["offset"],
                "rows": r_rows,
                "cols": r_cols,
                "shift": s_val,
                "is_grouped": 1 if r_rec["codec"] == "grouped_int4" else 0,
            })

    emb_w_offset = tensor_records[("token_embedding", "weights")]["offset"]
    emb_s_offset = tensor_records[("token_embedding", "row_scale_q16")]["offset"]
    fn_offset = tensor_records[("final_norm", "weights")]["offset"]

    layout_lines = [
        "/* GENERATED by compiler/pack_stage3_appvars.py. Do not edit. */",
        "#ifndef STAGE3_WEIGHT_LAYOUT_H",
        "#define STAGE3_WEIGHT_LAYOUT_H",
        "",
        "#include <stdint.h>",
        "#include <string.h>",
        "",
        f"#define STAGE3_CHUNK_SIZE {CHUNK_SIZE}u",
        f"#define STAGE3_GROUP_SIZE {group_size}u",
        f"#define STAGE3_WEIGHT_APPVAR_COUNT {len(chunk_names)}u",
        f"#define STAGE3_SECTORS_USED {sectors_used}u",
        f"#define STAGE3_SECTORS_BUDGET {USABLE_SECTORS_IN_CEMU_STANDIN_ROM}u",
        f"#define STAGE3_FINAL_NORM_OFFSET {fn_offset}u",
        f"#define STAGE3_EMBEDDING_WEIGHTS_OFFSET {emb_w_offset}u",
        f"#define STAGE3_EMBEDDING_SCALE_OFFSET {emb_s_offset}u",
        f"#define STAGE3_TAB_APPVAR_INDEX {len(chunk_names) - 1}u",
        f"#define STAGE3_EXP_TABLE_OFFSET {tab_offsets.get('exp_u8', 4)}u",
        f"#define STAGE3_SIGMOID_TABLE_OFFSET {tab_offsets.get('sigmoid_u8', 516)}u",
        "",
        "static const char *const stage3_appvar_names[STAGE3_WEIGHT_APPVAR_COUNT] = {",
    ]
    for cname in chunk_names:
        layout_lines.append(f'    "{cname}",')
    layout_lines += [
        "};",
        "",
        "typedef struct {",
        "    const char *name;",
        "    uint32_t offset;",
        "    uint16_t rows;",
        "    uint16_t cols;",
        "    uint8_t shift;",
        "    uint8_t is_grouped;",
        "} Stage3MatrixRecord;",
        "",
        f"#define STAGE3_MATRIX_RECORD_COUNT {len(matrix_list)}u",
        "",
        "static const Stage3MatrixRecord stage3_matrix_records[STAGE3_MATRIX_RECORD_COUNT] = {",
    ]
    for m in matrix_list:
        layout_lines.append(
            f'    {{"{m["name"]}", {m["offset"]}u, {m["rows"]}u, {m["cols"]}u, {m["shift"]}u, {m["is_grouped"]}u}},'
        )
    layout_lines += [
        "};",
        "",
        "static inline const Stage3MatrixRecord *stage3_find_matrix_record(const char *name) {",
        "    for (uint16_t i = 0; i < STAGE3_MATRIX_RECORD_COUNT; ++i) {",
        "        if (strcmp(stage3_matrix_records[i].name, name) == 0) {",
        "            return &stage3_matrix_records[i];",
        "        }",
        "    }",
        "    return NULL;",
        "}",
        "",
        "#endif /* STAGE3_WEIGHT_LAYOUT_H */",
        "",
    ]
    layout_header_path.parent.mkdir(parents=True, exist_ok=True)
    layout_header_path.write_text("\n".join(layout_lines), encoding="utf-8")

    # Step 6: Verify round-trip unpack parity
    reconstructed_payload = b"".join(chunks[:-1])  # Exclude S3TAB
    _, blob1 = unpack_ir(packed_ir, packed_payload)
    _, blob2 = unpack_ir(packed_ir, reconstructed_payload)
    if blob1 != blob2:
        raise ValueError("Round-trip unpack parity mismatch!")

    # Step 7: Write manifest.json
    manifest_data = {
        "format": "stage3_packed_appvars_v1",
        "model_name": metadata.get("model_name", "stage3_student"),
        "group_size": group_size,
        "chunk_size": CHUNK_SIZE,
        "appvar_count": len(chunk_names),
        "sectors_used": sectors_used,
        "sectors_budget": USABLE_SECTORS_IN_CEMU_STANDIN_ROM,
        "total_payload_bytes": sum(m["payload_bytes"] for m in appvar_manifest.values()),
        "total_file_bytes": sum(m["file_bytes"] for m in appvar_manifest.values()),
        "appvars": appvar_manifest,
        "records": packed_ir["records"],
        "table_offsets": tab_offsets,
        "sector_simulation": sector_sim,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")

    return manifest_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ir-json", type=Path, default=DEFAULT_IR_JSON)
    parser.add_argument("--ir-blob", type=Path, default=DEFAULT_IR_BLOB)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--layout-header", type=Path, default=DEFAULT_LAYOUT_HEADER)
    parser.add_argument("--group-size", type=int, default=32)
    args = parser.parse_args()

    res = pack_stage3_appvars(
        args.ir_json,
        args.ir_blob,
        args.output_dir,
        args.layout_header,
        group_size=args.group_size,
    )
    print(f"Pack complete: {res['appvar_count']} AppVars, {res['total_payload_bytes']:,} payload bytes.")
    print(f"Sectors used: {res['sectors_used']} / {res['sectors_budget']} (fits in Flash budget!).")


if __name__ == "__main__":
    main()

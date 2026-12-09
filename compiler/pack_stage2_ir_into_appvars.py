"""P5-T01.4.1: pack the Stage 2 IR into archived AppVars and a generated C layout header. Host only.

Input: build/P5-T01.1 (IR JSON and blob, validated by reference/validate_eclipse_ir.py) and the integer tables of
reference/integer_llama_reference.py. Layout follows docs/stage2_memory_budget.md, section 1 (archive):
  ECSW00..ECSW41  one AppVar per ternary matrix, index = 7 * layer + slot (wq, wk, wv, wo, w1, w2, w3):
                  magic "S2MT", packed 2-bit weights, uint16 Q8.8 group scales
  ECSE0..ECSE7    tied embedding (int8 codes, int32 Q16 row scales), 128 rows per AppVar: magic "S2EM"
  ECSN            RMSNorm weights int16 Q12, 13 vectors: layer0 attention, layer0 ffn, ..., final: magic "S2NO"
  ECSR            RoPE cos and sin rows for 128 positions, int32 Q16: magic "S2RO"
  ECST            exp table (1024) and sigmoid table (1024), int32 Q16: magic "S2TB"
Every AppVar starts with its 4-byte magic; offsets in the generated header count from the payload start (magic included).
Outputs: build/P5-T01.4/*.8xv, build/P5-T01.4/manifest.json, calc/infer_stage2_forward/src/stage2_weight_layout.h.
"""

import json
from pathlib import Path

from reference.fnv1a_32 import fnv1a_32
from reference.integer_llama_reference import build_exponent_table_q16, build_rope_tables_q16, build_sigmoid_table_q16
from reference.stage2_ternary_llama_reference import STAGE2_MODEL_ARGUMENTS, Stage2Config
from reference.validate_eclipse_ir import load_validated_eclipse_ir
from tools.calculator_appvar_io import MAXIMUM_APPVAR_PAYLOAD_BYTES, convert_raw_bytes_to_archived_appvar

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
IR_JSON_PATH = REPOSITORY_ROOT / "build/P5-T01.1/stage2_ternary_g128_student.eclipse.json"
IR_BLOB_PATH = REPOSITORY_ROOT / "build/P5-T01.1/stage2_ternary_g128_student.eclipse.bin"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.4"
HEADER_PATH = REPOSITORY_ROOT / "calc/infer_stage2_forward/src/stage2_weight_layout.h"
MAXIMUM_POSITIONS = 128
EMBEDDING_ROWS_PER_APPVAR = 128
TERNARY_SLOT_NAMES = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")
MAGIC_BYTES = 4
MATRIX_MAGIC, EMBEDDING_MAGIC, NORM_MAGIC, ROPE_MAGIC, TABLE_MAGIC = b"S2MT", b"S2EM", b"S2NO", b"S2RO", b"S2TB"


def _tensor_bytes(blob: bytes, tensor: dict) -> bytes:
    start = tensor["blob_offset_bytes"]
    return blob[start:start + tensor["blob_length_bytes"]]


def _appvar_name(prefix: str, index: int) -> str:
    name = f"{prefix}{index:02d}" if prefix == "ECSW" else f"{prefix}{index}"
    if len(name) > 8:
        raise ValueError(f"AppVar name {name!r} is longer than 8 characters")
    return name


def _pack_payload(magic: bytes, parts: list[bytes]) -> tuple[bytes, list[int]]:
    """Returns (payload with magic, offset of each part from the payload start). Parts are 4-byte aligned."""
    payload = bytearray(magic)
    offsets = []
    for part in parts:
        if len(payload) % 4:
            raise ValueError("internal error: unaligned part")
        offsets.append(len(payload))
        payload += part
    if len(payload) > MAXIMUM_APPVAR_PAYLOAD_BYTES:
        raise ValueError(f"AppVar payload of {len(payload)} bytes exceeds {MAXIMUM_APPVAR_PAYLOAD_BYTES}")
    return bytes(payload), offsets


def build_stage2_appvars(config: Stage2Config) -> tuple[dict, dict]:
    """Returns (dict AppVar name -> payload bytes, layout dict for the header and the manifest)."""
    metadata, blob = load_validated_eclipse_ir(IR_JSON_PATH, IR_BLOB_PATH)
    tensors = {tensor["tensor_name"]: tensor for tensor in metadata["tensors"]}
    layers = {layer["layer_name"]: layer for layer in metadata["layers"]}
    appvars: dict[str, bytes] = {}
    layout = {"matrix_names": [], "matrix_scale_offsets_bytes": [],
              "embedding_names": [], "embedding_rows_per_appvar": EMBEDDING_ROWS_PER_APPVAR}

    for layer_index in range(config.n_layers):
        for slot_index, slot_name in enumerate(TERNARY_SLOT_NAMES):
            layer = layers[f"layer{layer_index}.{slot_name}"]
            layer_tensors = {tensor["tensor_name"]: tensor for tensor in layer["tensors"]}
            parts = [_tensor_bytes(blob, layer_tensors["weights"]), _tensor_bytes(blob, layer_tensors["scales"])]
            payload, offsets = _pack_payload(MATRIX_MAGIC, parts)
            name = _appvar_name("ECSW", 7 * layer_index + slot_index)
            appvars[name] = payload
            layout["matrix_names"].append(name)
            layout["matrix_scale_offsets_bytes"].append(offsets[1])

    embedding_codes = _tensor_bytes(blob, tensors["tok_embeddings_int8"])
    embedding_scales = _tensor_bytes(blob, tensors["tok_embeddings_row_scale_q16"])
    row_bytes = config.dim
    for chunk_index in range(config.vocab_size // EMBEDDING_ROWS_PER_APPVAR):
        first_row, last_row = chunk_index * EMBEDDING_ROWS_PER_APPVAR, (chunk_index + 1) * EMBEDDING_ROWS_PER_APPVAR
        parts = [embedding_codes[first_row * row_bytes:last_row * row_bytes],
                 embedding_scales[first_row * 4:last_row * 4]]
        payload, offsets = _pack_payload(EMBEDDING_MAGIC, parts)
        name = _appvar_name("ECSE", chunk_index)
        appvars[name] = payload
        layout["embedding_names"].append(name)
    layout["embedding_codes_offset_bytes"] = offsets[0]
    layout["embedding_scales_offset_bytes"] = offsets[1]

    norm_parts = []
    for layer_index in range(config.n_layers):
        norm_parts.append(_tensor_bytes(blob, tensors[f"layer{layer_index}.attention_norm_q12"]))
        norm_parts.append(_tensor_bytes(blob, tensors[f"layer{layer_index}.ffn_norm_q12"]))
    norm_parts.append(_tensor_bytes(blob, tensors["norm_q12"]))
    payload, offsets = _pack_payload(NORM_MAGIC, norm_parts)
    appvars["ECSN"] = payload
    layout["norm_offsets_bytes"] = offsets  # attention(l) = 2l, ffn(l) = 2l+1, final = 2*n_layers

    cos_table, sin_table = build_rope_tables_q16(config, MAXIMUM_POSITIONS)
    payload, offsets = _pack_payload(ROPE_MAGIC, [cos_table.astype("<i4").tobytes(), sin_table.astype("<i4").tobytes()])
    appvars["ECSR"] = payload
    layout["rope_cos_offset_bytes"], layout["rope_sin_offset_bytes"] = offsets

    exponent_table = build_exponent_table_q16().astype("<i4").tobytes()
    sigmoid_table = build_sigmoid_table_q16().astype("<i4").tobytes()
    payload, offsets = _pack_payload(TABLE_MAGIC, [exponent_table, sigmoid_table])
    appvars["ECST"] = payload
    layout["exponent_table_offset_bytes"], layout["sigmoid_table_offset_bytes"] = offsets
    return appvars, layout


def write_layout_header(path: Path, config: Stage2Config, layout: dict) -> None:
    lines = [
        "/* GENERATED by compiler/pack_stage2_ir_into_appvars.py from build/P5-T01.1. Do not edit. */",
        "#ifndef STAGE2_WEIGHT_LAYOUT_H",
        "#define STAGE2_WEIGHT_LAYOUT_H",
        "",
        f"#define STAGE2_DIM {config.dim}",
        f"#define STAGE2_N_LAYERS {config.n_layers}",
        f"#define STAGE2_N_HEADS {config.n_heads}",
        f"#define STAGE2_N_KV_HEADS {config.n_kv_heads}",
        f"#define STAGE2_HIDDEN_DIM {config.hidden_dim}",
        f"#define STAGE2_VOCAB_SIZE {config.vocab_size}",
        f"#define STAGE2_MAXIMUM_POSITIONS {MAXIMUM_POSITIONS}",
        f"#define STAGE2_EMBEDDING_ROWS_PER_APPVAR {EMBEDDING_ROWS_PER_APPVAR}",
        f"#define STAGE2_EMBEDDING_CODES_OFFSET_BYTES {layout['embedding_codes_offset_bytes']}",
        f"#define STAGE2_EMBEDDING_SCALES_OFFSET_BYTES {layout['embedding_scales_offset_bytes']}",
        f"#define STAGE2_ROPE_COS_OFFSET_BYTES {layout['rope_cos_offset_bytes']}",
        f"#define STAGE2_ROPE_SIN_OFFSET_BYTES {layout['rope_sin_offset_bytes']}",
        f"#define STAGE2_EXPONENT_TABLE_OFFSET_BYTES {layout['exponent_table_offset_bytes']}",
        f"#define STAGE2_SIGMOID_TABLE_OFFSET_BYTES {layout['sigmoid_table_offset_bytes']}",
        "",
        "/* Matrix index = 7 * layer + slot, slots: wq, wk, wv, wo, w1, w2, w3. Weights start at offset 4 (after the magic);",
        "   the group scales start at stage2_matrix_scale_offset_bytes[index] (the matrices differ in size). */",
        f"#define STAGE2_MATRIX_APPVAR_COUNT {len(layout['matrix_names'])}",
        "static const char *const stage2_matrix_appvar_names[STAGE2_MATRIX_APPVAR_COUNT] = {",
    ]
    lines += [f"    \"{name}\"," for name in layout["matrix_names"]]
    lines += ["};", "static const unsigned long stage2_matrix_scale_offset_bytes[STAGE2_MATRIX_APPVAR_COUNT] = {"]
    lines += [f"    {offset}," for offset in layout["matrix_scale_offsets_bytes"]]
    lines += ["};", "", f"#define STAGE2_EMBEDDING_APPVAR_COUNT {len(layout['embedding_names'])}",
              "static const char *const stage2_embedding_appvar_names[STAGE2_EMBEDDING_APPVAR_COUNT] = {"]
    lines += [f"    \"{name}\"," for name in layout["embedding_names"]]
    lines += ["};", "", "#endif", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main() -> None:
    config = Stage2Config(**STAGE2_MODEL_ARGUMENTS)
    appvars, layout = build_stage2_appvars(config)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    manifest = {"appvar_count": len(appvars), "appvars": {}}
    total_archive_bytes = 0
    for name, payload in appvars.items():
        convert_raw_bytes_to_archived_appvar(payload, name, OUTPUT_DIRECTORY)
        manifest["appvars"][name] = {"bytes": len(payload), "fnv1a32": fnv1a_32(payload)}
        total_archive_bytes += len(payload)
    manifest["total_payload_bytes"] = total_archive_bytes
    manifest["layout"] = layout
    (OUTPUT_DIRECTORY / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    write_layout_header(HEADER_PATH, config, layout)
    print(json.dumps({"appvar_count": len(appvars), "total_payload_bytes": total_archive_bytes}))


if __name__ == "__main__":
    main()

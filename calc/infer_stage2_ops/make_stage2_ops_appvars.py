"""P5-T01.3.3: archived AppVars for program S2OPS (Stage 2 rmsnorm, rope, softmax and SwiGLU silu). Host only.

Inputs: golden/stage2_ops (written by compiler/write_stage2_op_vectors.py from the Stage 2 IR).
Outputs (build/P5-T01.3.3/): S2OPIN (inputs), S2OPTB (exp and sigmoid tables), S2OPGO (expected outputs), manifest.json.
Byte layouts below are the same constants as calc/infer_stage2_ops/src/main.c (checked by the test file).
"""

import json
from pathlib import Path

from reference.fnv1a_32 import fnv1a_32
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
OP_VECTOR_DIRECTORY = REPOSITORY_ROOT / "golden/stage2_ops"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.3.3"

# (name in golden/stage2_ops, byte count) in S2OPIN order
INPUT_PARTS = (
    ("rmsnorm_input_embedding_bos_q16_int32.bin", 1024),
    ("rmsnorm_weight_ffn_layer0_q12_int16.bin", 512),
    ("rope_input_wq_layer0_q16_int32.bin", 1024),
    ("rope_cos_row_position5_q16_int32.bin", 64),
    ("rope_sin_row_position5_q16_int32.bin", 64),
    ("softmax_input_w1_first128_q16_int32.bin", 512),
    ("silu_input_gate_w1_q16_int32.bin", 2560),
    ("silu_input_up_w3_q16_int32.bin", 2560),
)
TABLE_PARTS = (
    ("softmax_exponent_table_q16_int32.bin", 4096),
    ("silu_sigmoid_table_q16_int32.bin", 4096),
)
# (name, byte count, golden manifest key) in S2OPGO order
OUTPUT_PARTS = (
    ("rmsnorm_expected_output_q16_int32.bin", 1024),
    ("rope_expected_output_q16_int32.bin", 1024),
    ("softmax_expected_output_q16_int32.bin", 512),
    ("silu_expected_output_q16_int32.bin", 2560),
)


def _concatenate_parts(parts: tuple) -> bytes:
    chunks = []
    for file_name, expected_bytes in parts:
        data = (OP_VECTOR_DIRECTORY / file_name).read_bytes()
        if len(data) != expected_bytes:
            raise ValueError(f"{file_name} is {len(data)} bytes, expected {expected_bytes}")
        chunks.append(data)
    return b"".join(chunks)


def main() -> None:
    op_manifest = json.loads((OP_VECTOR_DIRECTORY / "manifest.json").read_text())
    input_blob = _concatenate_parts(INPUT_PARTS)
    table_blob = _concatenate_parts(TABLE_PARTS)
    expected_blob = _concatenate_parts(OUTPUT_PARTS)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for appvar_name, payload in (("S2OPIN", input_blob), ("S2OPTB", table_blob), ("S2OPGO", expected_blob)):
        convert_raw_bytes_to_archived_appvar(payload, appvar_name, OUTPUT_DIRECTORY)
    manifest = {
        "program": "S2OPS",
        "measurement_label": "host-int (golden) for CEmu-standin-rom runs",
        "appvar_bytes": {"S2OPIN": len(input_blob), "S2OPTB": len(table_blob), "S2OPGO": len(expected_blob)},
        "per_op_fnv1a32": {
            file_name: op_manifest["files"][file_name]["fnv1a32"] for file_name, _ in OUTPUT_PARTS
        },
    }
    for file_name, _ in OUTPUT_PARTS:
        if fnv1a_32((OP_VECTOR_DIRECTORY / file_name).read_bytes()) != manifest["per_op_fnv1a32"][file_name]:
            raise ValueError(f"hash mismatch for {file_name}")
    (OUTPUT_DIRECTORY / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

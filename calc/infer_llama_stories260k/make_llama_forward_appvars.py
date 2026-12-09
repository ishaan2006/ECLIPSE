"""Build the archived AppVars for program LLAMAI (P3-T05.4.4 and P3-T05.4.5). Host only.

Greedy check (P3-T05.4.5): the calculator starts from BOS and decodes 32 tokens by itself (argmax, first maximum
wins). Each position must give the golden token and the golden FNV-1a 32 hash of its 512 logits.
Outputs (build/P3-T05.4.4/):
  LLTAB   tables with magic "LLTB": exp int32 [1024], sigmoid int32 [1024], rope cos int32 [128 x 4], rope sin int32 [128 x 4]
  LLFIN   the start token (BOS), int32
  LLFGO   per position: golden token int32, FNV-1a 32 of the 512 Q16 logits (int32 each), 32 positions
Weights come from the LLW chunks of compiler/pack_eclipse_ir_into_appvars.py (build/P3-T05.4.3), not from here.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.fnv1a_32 import fnv1a_32
from reference.integer_llama_reference import QuantizedLlama
from reference.llama2c_checkpoint_reader import read_llama2c_checkpoint
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

CHECKPOINT_PATH = REPOSITORY_ROOT / "third_party/tinyllamas/stories260K.bin"
GOLDEN_PATH = REPOSITORY_ROOT / "tests/golden/stories260k_integer_greedy_tokens.json"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/P3-T05.4.4"
CALCULATOR_MAXIMUM_POSITIONS = 64
GREEDY_POSITIONS = 32
TABLE_MAGIC_ASCII = b"LLTB"
BEGINNING_OF_SEQUENCE_ID = 1



def int32_bytes(values) -> bytes:
    array = np.asarray(values, dtype=np.int64)
    if np.max(np.abs(array)) > 2**31 - 1:
        raise OverflowError("value does not fit int32")
    return array.astype("<i4").tobytes()


def main() -> None:
    config, float_tensors = read_llama2c_checkpoint(CHECKPOINT_PATH)
    model = QuantizedLlama(config, float_tensors, maximum_positions=CALCULATOR_MAXIMUM_POSITIONS)
    golden_tokens = json.loads(GOLDEN_PATH.read_text())["token_ids"][:GREEDY_POSITIONS]

    # Greedy path of the host reference: position p gets the token produced at p - 1 (BOS at p = 0).
    expected_records = []
    generated_tokens, token_id = [], BEGINNING_OF_SEQUENCE_ID
    for position in range(GREEDY_POSITIONS):
        logits_q16 = model.forward(token_id, position)
        next_token_id = int(np.argmax(logits_q16))
        logits_hash = fnv1a_32(int32_bytes(logits_q16))
        expected_records.append(int32_bytes([next_token_id]) + np.array([logits_hash], dtype='<u4').tobytes())
        generated_tokens.append(next_token_id)
        token_id = next_token_id
    if generated_tokens != golden_tokens:
        raise ValueError("64-position reference disagrees with the frozen 128-position golden path")

    tables_blob = (
        TABLE_MAGIC_ASCII
        + int32_bytes(model.exponent_table)
        + int32_bytes(model.sigmoid_table)
        + int32_bytes(model.rope_cos_q16)
        + int32_bytes(model.rope_sin_q16)
    )
    inputs_blob = int32_bytes([BEGINNING_OF_SEQUENCE_ID])
    expected_blob = b"".join(expected_records)

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    appvar_files = {"LLTAB": tables_blob, "LLFIN": inputs_blob, "LLFGO": expected_blob}
    manifest = {
        "greedy_positions": GREEDY_POSITIONS,
        "generated_token_ids": generated_tokens,
        "fnv1a_32_of_generated_token_ids": fnv1a_32(int32_bytes(generated_tokens)),
        "appvars": {},
    }
    for appvar_name, raw_bytes in appvar_files.items():
        convert_raw_bytes_to_archived_appvar(raw_bytes, appvar_name, OUTPUT_DIRECTORY)
        manifest["appvars"][appvar_name] = {"bytes": len(raw_bytes), "sha256": hashlib.sha256(raw_bytes).hexdigest()}
    (OUTPUT_DIRECTORY / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"generated_token_ids": generated_tokens, "fnv1a_32": manifest["fnv1a_32_of_generated_token_ids"]}))


if __name__ == "__main__":
    main()

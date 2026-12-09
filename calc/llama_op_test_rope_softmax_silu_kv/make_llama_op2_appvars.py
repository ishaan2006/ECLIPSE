"""Build the archived AppVars for program LLOP2 (P3-T05.4.2): rope, softmax, silu and kv store of stories260K. Host only.

Every expected value comes from the methods of reference/integer_llama_reference.py (QuantizedLlama), so the
calculator is checked against the same code that makes the golden vectors. Outputs (build/P3-T05.4.2/):
  LLO2TB   tables: magic "LLO2", exp table int32 [1024], sigmoid table int32 [1024], rope cos int32 [128 x 4],
           rope sin int32 [128 x 4]
  LLO2IN   per op, four cases (see OP2 layouts below), little-endian int32
  LLO2GO   expected outputs for the same cases, little-endian int32
Input layouts (int32 each):
  rope     position, q_q16[64]                     (4 cases)
  softmax  scores_q16[40]                          (4 cases)
  silu     x_q16[64]                               (4 cases)
  kv       v_q16[32]                               (4 cases)
Output layouts (int32 each):
  rope     rotated_q16[64]
  softmax  weights_q16[40]
  silu     output_q16[64]
  kv       clipped_q8[32] (int16 range), saturated_count
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.fnv1a_32 import fnv1a_32
from reference.integer_llama_reference import (
    QuantizedLlama,
    matmul_int8_q16,
    rmsnorm_q16,
    silu_q16,
    softmax_q16,
)
from reference.llama2c_checkpoint_reader import read_llama2c_checkpoint
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

CONVBIN_PATH = REPOSITORY_ROOT / "CEdev/bin/convbin"
CHECKPOINT_PATH = REPOSITORY_ROOT / "third_party/tinyllamas/stories260K.bin"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/P3-T05.4.2"
TABLE_MAGIC_ASCII = b"LLO2"
ROPE_POSITIONS_UNDER_TEST = (0, 1, 7, 31)
ROPE_MAXIMUM_POSITIONS = 128
SOFTMAX_LENGTH = 40
CASES_PER_OPERATION = 4
RANDOM_SEED = 20261110
Q16_ONE = 1 << 16



def int32_bytes(values) -> bytes:
    array = np.asarray(values, dtype=np.int64)
    if np.max(np.abs(array)) > 2**31 - 1:
        raise OverflowError("value does not fit int32")
    return array.astype("<i4").tobytes()


def build_table_blob(model: QuantizedLlama) -> bytes:
    if model.rope_cos_q16.shape != (ROPE_MAXIMUM_POSITIONS, 4):
        raise ValueError(f"unexpected rope table shape {model.rope_cos_q16.shape}")
    return (
        TABLE_MAGIC_ASCII
        + int32_bytes(model.exponent_table)
        + int32_bytes(model.sigmoid_table)
        + int32_bytes(model.rope_cos_q16)
        + int32_bytes(model.rope_sin_q16)
    )


def build_inputs_and_expected_outputs(model: QuantizedLlama):
    random_generator = np.random.default_rng(RANDOM_SEED)
    embedding_int8, embedding_scale_q16 = model.embedding
    rms_weight = model.matrices["rms_att_weight"][0]
    wq_matrix = model.matrices["wq"][0]

    input_parts, expected_parts = [], []

    # rope: q vectors from a real token through rmsnorm and Wq of layer 0
    for position in ROPE_POSITIONS_UNDER_TEST:
        token_id = 403 if position % 2 else 261
        x_q16 = embedding_int8[token_id].astype(np.int64) * embedding_scale_q16[token_id]
        q_q16 = matmul_int8_q16(*wq_matrix, rmsnorm_q16(x_q16, rms_weight))
        rotated_q16 = model._rotate_pairs(q_q16, position)
        input_parts.append(int32_bytes([position]) + int32_bytes(q_q16))
        expected_parts.append(int32_bytes(rotated_q16))

    # softmax: attention-score-like vectors; the last one spreads beyond the exponent table range (zero entries)
    for case_index in range(CASES_PER_OPERATION):
        spread_q16 = 3 * Q16_ONE if case_index < CASES_PER_OPERATION - 1 else 40 * Q16_ONE
        scores_q16 = random_generator.integers(-spread_q16, spread_q16, size=SOFTMAX_LENGTH, dtype=np.int64)
        weights_q16 = softmax_q16(scores_q16, model.exponent_table)
        input_parts.append(int32_bytes(scores_q16))
        expected_parts.append(int32_bytes(weights_q16))

    # silu: x values inside and outside the sigmoid table range [-8, 8]
    for _ in range(CASES_PER_OPERATION):
        x_q16 = random_generator.integers(-12 * Q16_ONE, 12 * Q16_ONE, size=64, dtype=np.int64)
        input_parts.append(int32_bytes(x_q16))
        expected_parts.append(int32_bytes(silu_q16(x_q16, model.sigmoid_table)))

    # kv store: vectors whose Q8 values saturate int16 for about half the entries
    for _ in range(CASES_PER_OPERATION):
        v_q16 = random_generator.integers(-(1 << 24), 1 << 24, size=32, dtype=np.int64)
        cache_scratch = np.zeros((1, 1, 32), dtype=np.int64)
        saturations_before = model.saturated_kv_cache_writes
        model._store_kv(cache_scratch, 0, 0, v_q16)
        saturated_count = model.saturated_kv_cache_writes - saturations_before
        input_parts.append(int32_bytes(v_q16))
        expected_parts.append(int32_bytes(cache_scratch[0, 0]) + int32_bytes([saturated_count]))

    return b"".join(input_parts), b"".join(expected_parts)


def main() -> None:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"stories260K checkpoint missing at {CHECKPOINT_PATH}; run P0-T05")
    config, float_tensors = read_llama2c_checkpoint(CHECKPOINT_PATH)
    model = QuantizedLlama(config, float_tensors)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    tables_blob = build_table_blob(model)
    inputs_blob, expected_blob = build_inputs_and_expected_outputs(model)
    appvar_files = {"LLO2TB": tables_blob, "LLO2IN": inputs_blob, "LLO2GO": expected_blob}
    manifest = {
        "rope_positions": list(ROPE_POSITIONS_UNDER_TEST),
        "fnv1a_32_of_expected_bytes": fnv1a_32(expected_blob),
        "appvars": {},
    }
    for appvar_name, raw_bytes in appvar_files.items():
        convert_raw_bytes_to_archived_appvar(raw_bytes, appvar_name, OUTPUT_DIRECTORY)
        manifest["appvars"][appvar_name] = {"bytes": len(raw_bytes), "sha256": hashlib.sha256(raw_bytes).hexdigest()}
    (OUTPUT_DIRECTORY / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

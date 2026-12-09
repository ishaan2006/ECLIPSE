"""Build the archived AppVars for program LLOPT (P3-T05.4.1): rmsnorm and int8 matmul of stories260K. Host only.

Inputs: third_party/tinyllamas/stories260K.bin (layer 0 weights) read through reference/integer_llama_reference.py.
Outputs (build/P3-T05.4.1/): archived AppVars made with CEdev's convbin.
  LLOPW   layer-0 weights: magic "LLOP", rms_att weight int16 Q12 [64], wq int8 [64x64] + row scales int32 Q16 [64],
          w1 int8 [172x64] + row scales int32 Q16 [172]
  LLOPIN  4 input vectors, int32 Q16 [64] each (embedding rows of 4 tokens, dequantized the same way as the reference)
  LLOPGO  expected int32 little-endian outputs per case: rmsnorm [64], wq matmul [64], w1 matmul [172]
Also writes manifest.json with the SHA-256 of each AppVar raw file and an FNV-1a 32 hash over all expected bytes.
Every value is produced by reference/integer_llama_reference.py; the C program must reproduce them byte for byte.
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
    check_fits_in_int32,
    matmul_int8_q16,
    rmsnorm_q16,
)
from reference.llama2c_checkpoint_reader import read_llama2c_checkpoint
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

CONVBIN_PATH = REPOSITORY_ROOT / "CEdev/bin/convbin"
CHECKPOINT_PATH = REPOSITORY_ROOT / "third_party/tinyllamas/stories260K.bin"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/P3-T05.4.1"
OP_TEST_TOKEN_IDS = (1, 403, 261, 378)  # BOS and three golden-path tokens
LAYER_INDEX = 0
MAGIC_ASCII = b"LLOP"
MAXIMUM_ABSOLUTE_INPUT_Q16 = 1 << 20  # keeps the int64 sum of squares far from overflow



def pack_layer_weights(model: QuantizedLlama) -> bytes:
    rms_att_q12 = np.asarray(model.matrices["rms_att_weight"][LAYER_INDEX], dtype="<i2")
    wq_int8, wq_scale_q16 = model.matrices["wq"][LAYER_INDEX]
    w1_int8, w1_scale_q16 = model.matrices["w1"][LAYER_INDEX]
    if wq_int8.shape != (64, 64) or w1_int8.shape != (172, 64):
        raise ValueError(f"unexpected layer shapes wq {wq_int8.shape}, w1 {w1_int8.shape}")
    blob = (
        MAGIC_ASCII
        + rms_att_q12.tobytes()
        + wq_int8.astype(np.int8).tobytes()
        + np.asarray(wq_scale_q16, dtype="<i4").tobytes()
        + w1_int8.astype(np.int8).tobytes()
        + np.asarray(w1_scale_q16, dtype="<i4").tobytes()
    )
    return blob


def build_expected_outputs_and_inputs(model: QuantizedLlama):
    input_blobs, expected_blobs = [], []
    rms_weight = model.matrices["rms_att_weight"][LAYER_INDEX]
    wq_matrix = model.matrices["wq"][LAYER_INDEX]
    w1_matrix = model.matrices["w1"][LAYER_INDEX]
    embedding_int8, embedding_scale_q16 = model.embedding
    for token_id in OP_TEST_TOKEN_IDS:
        x_q16 = embedding_int8[token_id].astype(np.int64) * embedding_scale_q16[token_id]
        if np.max(np.abs(x_q16)) >= MAXIMUM_ABSOLUTE_INPUT_Q16:
            raise ValueError(f"input vector for token {token_id} exceeds the op-test bound")
        normed_q16 = rmsnorm_q16(x_q16, rms_weight)
        wq_output_q16 = matmul_int8_q16(*wq_matrix, normed_q16)
        w1_output_q16 = matmul_int8_q16(*w1_matrix, normed_q16)
        for array in (normed_q16, wq_output_q16, w1_output_q16):
            check_fits_in_int32(array, f"op test token {token_id}")
        input_blobs.append(x_q16.astype("<i4").tobytes())
        expected_blobs.append(
            normed_q16.astype("<i4").tobytes() + wq_output_q16.astype("<i4").tobytes() + w1_output_q16.astype("<i4").tobytes()
        )
    return b"".join(input_blobs), b"".join(expected_blobs)


def main() -> None:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"stories260K checkpoint missing at {CHECKPOINT_PATH}; run P0-T05")
    config, float_tensors = read_llama2c_checkpoint(CHECKPOINT_PATH)
    model = QuantizedLlama(config, float_tensors)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    weights_blob = pack_layer_weights(model)
    inputs_blob, expected_blob = build_expected_outputs_and_inputs(model)
    appvar_files = {
        "LLOPW": weights_blob,
        "LLOPIN": inputs_blob,
        "LLOPGO": expected_blob,
    }
    manifest = {
        "token_ids": list(OP_TEST_TOKEN_IDS),
        "layer_index": LAYER_INDEX,
        "fnv1a_32_of_expected_bytes": fnv1a_32(expected_blob),
        "appvars": {},
    }
    for appvar_name, raw_bytes in appvar_files.items():
        convert_raw_bytes_to_archived_appvar(raw_bytes, appvar_name, OUTPUT_DIRECTORY)
        manifest["appvars"][appvar_name] = {
            "bytes": len(raw_bytes),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }
    (OUTPUT_DIRECTORY / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

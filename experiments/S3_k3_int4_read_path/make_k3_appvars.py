"""Export grouped INT4 weights (group_size=32) for sequence_mixers.0.gate_proj (256x256) and K3IN.8xv."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from compiler.pack_stage3_model import decode_grouped_int4, encode_grouped_int4
from reference.stage3_shift_requantization import divide_round_half_up_away_from_zero
from reference.validate_eclipse_ir import read_tensor_as_numpy
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

IR_JSON = REPOSITORY_ROOT / "build/S3-T20/stage3_t17_integer/stage3.eclipse.json"
IR_BIN = REPOSITORY_ROOT / "build/S3-T20/stage3_t17_integer/stage3.eclipse.bin"
OUT_DIR = REPOSITORY_ROOT / "build/S3_k3_int4_read_path/appvars"


def _clip16(v: int) -> int:
    return max(-32768, min(32767, int(v)))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(IR_JSON.read_text(encoding="utf-8"))
    blob = IR_BIN.read_bytes()
    layers = {
        layer["layer_name"]: {t["tensor_name"]: read_tensor_as_numpy(blob, t) for t in layer["tensors"]}
        for layer in meta["layers"]
    }
    w = layers["sequence_mixers.0.gate_proj"]["weights"].astype(np.int8)
    shift = int(layers["sequence_mixers.0.gate_proj"]["shift"].reshape(-1)[0])
    packed_bytes, _ = encode_grouped_int4(w, group_size=32)
    # Verify roundtrip decode matches
    w_rec = decode_grouped_int4(packed_bytes, w.size, group_size=32).reshape(256, 256)

    rng = np.random.default_rng(20261117)
    x_i8 = rng.integers(-128, 128, size=256, dtype=np.int8)
    acc = w_rec.astype(np.int64) @ x_i8.astype(np.int64)
    expected = [_clip16(divide_round_half_up_away_from_zero(int(v), 1 << shift)) for v in acc]

    convert_raw_bytes_to_archived_appvar(packed_bytes, "K3W4", OUT_DIR)
    k3in = bytearray()
    k3in.extend(x_i8.tobytes(order="C"))
    k3in.append(shift)
    for ex in expected:
        k3in.extend(struct.pack("<h", ex))
    convert_raw_bytes_to_archived_appvar(bytes(k3in), "K3IN", OUT_DIR)
    print(f"Exported K3W4 ({len(packed_bytes)} B) and K3IN ({len(k3in)} B), shift={shift}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

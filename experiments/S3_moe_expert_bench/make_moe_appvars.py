"""Export real Stage 3 MoE layer weights (mlps.0.router, mlps.0.up.0, mlps.0.down.0) to .8xv AppVars."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.stage3_shift_requantization import divide_round_half_up_away_from_zero
from reference.validate_eclipse_ir import read_tensor_as_numpy
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

IR_JSON = REPOSITORY_ROOT / "build/S3-T20/stage3_t17_integer/stage3.eclipse.json"
IR_BIN = REPOSITORY_ROOT / "build/S3-T20/stage3_t17_integer/stage3.eclipse.bin"
OUT_DIR = REPOSITORY_ROOT / "build/S3_moe_expert_bench/appvars"


def _clip16(v: int) -> int:
    return max(-32768, min(32767, int(v)))


def _clip8(v: int) -> int:
    return max(-128, min(127, int(v)))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(IR_JSON.read_text(encoding="utf-8"))
    blob = IR_BIN.read_bytes()
    layers = {
        layer["layer_name"]: {t["tensor_name"]: read_tensor_as_numpy(blob, t) for t in layer["tensors"]}
        for layer in meta["layers"]
    }

    rng = np.random.default_rng(20261118)
    x_i8 = rng.integers(-128, 128, size=256, dtype=np.int8)

    router_w = layers["mlps.0.router"]["weights"].astype(np.int8)   # (4, 256)
    router_s = int(layers["mlps.0.router"]["shift"].reshape(-1)[0])
    up_w = layers["mlps.0.up.0"]["weights"].astype(np.int8)           # (256, 256)
    up_s = int(layers["mlps.0.up.0"]["shift"].reshape(-1)[0])
    down_w = layers["mlps.0.down.0"]["weights"].astype(np.int8)       # (256, 256)
    down_s = int(layers["mlps.0.down.0"]["shift"].reshape(-1)[0])

    # Export AppVars (weights stored as uint8 = w_i8 + 128, matching K1 convention)
    convert_raw_bytes_to_archived_appvar((router_w.astype(np.int16) + 128).astype(np.uint8).tobytes(), "MOER", OUT_DIR)
    up_u8 = (up_w.astype(np.int16) + 128).astype(np.uint8).tobytes()
    convert_raw_bytes_to_archived_appvar(up_u8[:32768], "MOEU0", OUT_DIR)
    convert_raw_bytes_to_archived_appvar(up_u8[32768:], "MOEU1", OUT_DIR)
    down_u8 = (down_w.astype(np.int16) + 128).astype(np.uint8).tobytes()
    convert_raw_bytes_to_archived_appvar(down_u8[:32768], "MOED0", OUT_DIR)
    convert_raw_bytes_to_archived_appvar(down_u8[32768:], "MOED1", OUT_DIR)

    # Exact integer references for router (4), up (256), and Top-32 sparse down (256)
    router_exp = [
        _clip16(divide_round_half_up_away_from_zero(int(np.dot(router_w[r].astype(np.int32), x_i8.astype(np.int32))), 1 << router_s))
        for r in range(4)
    ]
    up_exp = [
        _clip16(divide_round_half_up_away_from_zero(int(np.dot(up_w[r].astype(np.int32), x_i8.astype(np.int32))), 1 << up_s))
        for r in range(256)
    ]
    # Top-32 active indices from up_exp (ties -> lowest index), clamped to int8 for down input
    top32_idx = sorted(range(256), key=lambda i: (-up_exp[i], i))[:32]
    top32_idx.sort()
    h_sparse_i8 = np.array([_clip8(up_exp[i]) for i in top32_idx], dtype=np.int8)

    down_exp = [
        _clip16(divide_round_half_up_away_from_zero(
            int(np.dot(down_w[r, top32_idx].astype(np.int32), h_sparse_i8.astype(np.int32))),
            1 << down_s,
        ))
        for r in range(256)
    ]

    router_rsums = [int(router_w[r].astype(np.int32).sum()) for r in range(4)]
    up_rsums = [int(up_w[r].astype(np.int32).sum()) for r in range(256)]
    down_rsums = [int(down_w[r, top32_idx].astype(np.int32).sum()) for r in range(256)]

    # Pack MOEIN: x_i8[256] + shifts[3] + pad[1] + top32_idx[32] + h_sparse_i8[32] + rsums[516]*i16 + expected[516]*i16
    buf = bytearray()
    buf.extend(x_i8.astype(np.int8).tobytes())
    buf.extend(bytes([router_s, up_s, down_s, 0]))
    buf.extend(bytes(top32_idx))
    buf.extend(h_sparse_i8.astype(np.int8).tobytes())
    for v in router_rsums + up_rsums + down_rsums:
        buf.extend(struct.pack("<h", v))
    for v in router_exp + up_exp + down_exp:
        buf.extend(struct.pack("<h", v))
    convert_raw_bytes_to_archived_appvar(bytes(buf), "MOEIN", OUT_DIR)
    print(f"Exported MoE AppVars to {OUT_DIR} (MOEIN={len(buf)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

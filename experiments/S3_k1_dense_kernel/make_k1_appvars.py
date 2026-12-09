"""Export the 4 real Stage 3 INT8 layers (256x256, 64x256, 256x64, 1024x256) into archived .8xv AppVars for K1."""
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
OUT_DIR = REPOSITORY_ROOT / "build/S3_k1_dense_kernel/appvars"

LAYER_SPECS = [
    ("sequence_mixers.0.gate_proj", "K1GP", 256, 256, 128),
    ("sequence_mixers.3.k_proj", "K1KP", 64, 256, 64),
    ("sequence_mixers.3.o_proj", "K1OP", 256, 64, 256),
    ("token_head", "K1TH", 1024, 256, 128),
]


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

    rng = np.random.default_rng(20261117)
    x_256 = rng.integers(-128, 128, size=256, dtype=np.int8)

    all_row_sums: list[int] = []
    all_expected: list[int] = []
    shifts: list[int] = []

    for layer_name, appvar_prefix, rows, cols, chunk_rows in LAYER_SPECS:
        w = layers[layer_name]["weights"].astype(np.int8)
        shift = int(layers[layer_name]["shift"].reshape(-1)[0])
        assert w.shape == (rows, cols)
        shifts.append(shift)

        w_u8 = (w.astype(np.int16) + 128).astype(np.uint8)
        num_chunks = (rows + chunk_rows - 1) // chunk_rows
        for c in range(num_chunks):
            chunk = w_u8[c * chunk_rows : (c + 1) * chunk_rows, :]
            name = appvar_prefix if num_chunks == 1 else f"{appvar_prefix}{c}"
            convert_raw_bytes_to_archived_appvar(chunk.tobytes(order="C"), name, OUT_DIR)

        x_in = x_256[:cols]
        acc = w.astype(np.int64) @ x_in.astype(np.int64)
        for r in range(rows):
            all_row_sums.append(int(w[r].astype(np.int32).sum()))
            val = divide_round_half_up_away_from_zero(int(acc[r]), 1 << shift)
            all_expected.append(_clip16(val))

    # Pack K1IN: [256B x_256][4B shifts][1600*2B row_sums][1600*2B expected_i16]
    k1in_payload = bytearray()
    k1in_payload.extend(x_256.tobytes(order="C"))
    k1in_payload.extend(bytes(shifts))
    for rs in all_row_sums:
        k1in_payload.extend(struct.pack("<h", rs))
    for ex in all_expected:
        k1in_payload.extend(struct.pack("<h", ex))
    convert_raw_bytes_to_archived_appvar(bytes(k1in_payload), "K1IN", OUT_DIR)

    manifest = {
        "layers": [
            {"name": n, "rows": r, "cols": c, "shift": s}
            for (n, _, r, c, _), s in zip(LAYER_SPECS, shifts)
        ],
        "total_outputs": len(all_expected),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Exported K1 AppVars to {OUT_DIR}: total_outputs={len(all_expected)}, shifts={shifts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

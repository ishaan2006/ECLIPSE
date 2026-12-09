"""Pack five minGRU activation fixtures, ten archived matrices and their signed-i16 oracle."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.S3_k1_dense_kernel.make_k1_appvars import IR_BIN, IR_JSON
from experiments.S3_k1_dense_kernel.make_k1_appvars import OUT_DIR as K1_DIR
from reference.fnv1a_32 import fnv1a_32
from reference.stage3_shift_requantization import requantize_by_power_of_two
from reference.validate_eclipse_ir import read_tensor_as_numpy
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

BUILD = ROOT / "build/S3_mingru_bench"
MIXERS = (0, 1, 2, 4, 5)


def pack() -> tuple[list[Path], dict]:
    destination = BUILD / "appvars"
    destination.mkdir(exist_ok=True, parents=True)
    blob = IR_BIN.read_bytes()
    layers = {layer["layer_name"]: layer for layer in json.loads(IR_JSON.read_text())["layers"]}
    rng = np.random.default_rng(20261117)  # First vector matches K1IN.
    activations = rng.integers(-128, 128, size=(5, 256), dtype=np.int8)
    k1in = (K1_DIR / "K1IN.bin").read_bytes()
    if activations[0].tobytes() != k1in[:256]:
        raise ValueError("First input differs from K1IN")
    shifts, sums, expected, files, names = [], [], [], [], []
    for index, mixer in enumerate(MIXERS):
        for kind in ("gate", "cand"):
            name = f"sequence_mixers.{mixer}.{kind}_proj"
            tensors = {t["tensor_name"]: read_tensor_as_numpy(blob, t) for t in layers[name]["tensors"]}
            w = tensors["weights"]
            if w.shape != (256, 256) or w.dtype != np.int8:
                raise ValueError(f"Unexpected weights in {name}")
            shift = int(tensors["shift"].item())
            if shift not in (9, 10):
                raise ValueError(f"Unsupported shift {shift} in {name}")
            w64 = w.astype(np.int64)
            # Iteration 7 shares a signed shift for both signs. Prove the rounded
            # doubled accumulator fits for *every* signed INT8 input to these rows.
            if 2 * 128 * np.abs(w64).sum(axis=1).max() + (1 << shift) >= 1 << 23:
                raise ValueError(f"Signed shift overflow bound exceeded in {name}")
            acc = w64 @ activations[index].astype(np.int64)
            sums.extend(w64.sum(axis=1).tolist())
            expected.extend(requantize_by_power_of_two(int(a), shift) for a in acc)
            shifts.append(shift)
            names.append(name)
            # Same two archived, biased-u8 row blocks as K1GP0/K1GP1.
            for half, block in enumerate(np.split(w64 + 128, 2)):
                raw = block.astype(np.uint8).tobytes()
                if mixer == 0 and kind == "gate":
                    var = f"K1GP{half}"
                    if (K1_DIR / f"{var}.bin").read_bytes() != raw:
                        raise ValueError(f"Stale K1 weights in {var}")
                    files.append(K1_DIR / f"{var}.8xv")
                else:
                    var = f"MG{index}{kind[0].upper()}{half}"
                    files.append(convert_raw_bytes_to_archived_appvar(raw, var, destination))
    if len(expected) != 2560 or max(map(abs, sums + expected)) > 32767:
        raise ValueError("Unexpected fixture size or i16 overflow")
    golden = np.asarray(expected, dtype="<i2").tobytes()
    k1_expected_offset = 256 + 4 + 2 * 1600
    if golden[:512] != k1in[k1_expected_offset : k1_expected_offset + 512]:
        raise ValueError("First gate oracle differs from K1IN")
    payload = activations.tobytes() + bytes(shifts) + np.asarray(sums, dtype="<i2").tobytes() + golden
    files.append(convert_raw_bytes_to_archived_appvar(payload, "MGIN", destination))
    manifest = {
        "matrices": names,
        "shifts": shifts,
        "fixture_sha256": hashlib.sha256(payload).hexdigest(),
        "weights_blob_sha256": hashlib.sha256(blob).hexdigest(),
        "output_fnv1a32": fnv1a_32(golden),
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return files, manifest

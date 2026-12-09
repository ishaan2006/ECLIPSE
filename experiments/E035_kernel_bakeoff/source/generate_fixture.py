"""Generate deterministic 256x256 ternary E035 fixture and signed-int32 oracle."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "golden/stage3_kernel/e035_matrix.json"
SEED = 20261112
WIDTH = 256
ACTIVE_PER_ROW = 32


def generate() -> dict:
    rng = random.Random(SEED)
    matrix = [[0] * WIDTH for _ in range(WIDTH)]
    for row in matrix:
        for column in rng.sample(range(WIDTH), ACTIVE_PER_ROW):
            row[column] = rng.choice((-1, 1))
    inputs = [rng.randint(-128, 127) for _ in range(WIDTH)]
    outputs = [sum(weight * value for weight, value in zip(row, inputs, strict=True)) for row in matrix]
    assert all(-(1 << 31) <= value < (1 << 31) for value in outputs)
    payload = {"seed": SEED, "shape": [WIDTH, WIDTH], "active_per_row": ACTIVE_PER_ROW,
               "matrix_ternary": matrix, "input_signed_int8": inputs, "expected_int32": outputs}
    canonical = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    payload["sha256_without_digest"] = hashlib.sha256(canonical).hexdigest()
    return payload


if __name__ == "__main__":
    fixture = generate()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(fixture, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(OUTPUT), "rows": 256, "active_per_row": 32,
                      "outputs": len(fixture["expected_int32"]), "sha256": fixture["sha256_without_digest"]}))

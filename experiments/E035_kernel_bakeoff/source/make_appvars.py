"""Pack the committed E035 matrix fixture for the calculator bake-off."""
from __future__ import annotations

import json
from pathlib import Path

from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "golden/stage3_kernel/e035_matrix.json"
OUTPUT = ROOT / "build/E035_appvars"


def main() -> None:
    data = json.loads(FIXTURE.read_text())
    weights = bytes(value + 128 for row in data["matrix_ternary"] for value in row)
    activations = bytes(value + 128 for value in data["input_signed_int8"])
    expected = b"".join(int(value).to_bytes(4, "little", signed=True) for value in data["expected_int32"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    payloads = {
        "T10W0": weights[: 128 * 256],
        "T10W1": weights[128 * 256 :],
        "T10A": activations,
        "T10GO": expected,
    }
    for name, payload in payloads.items():
        convert_raw_bytes_to_archived_appvar(payload, name, OUTPUT)
    print(json.dumps({"appvars": {name: len(payload) for name, payload in payloads.items()}}))


if __name__ == "__main__":
    main()

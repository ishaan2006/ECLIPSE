"""P5-T01.4.3: host-side AppVars for program S2FWD's 32-step greedy check. Host only.

Writes:
  build/P5-T01.4/S2GOLD.8xv                 golden per-step logits hash and token (from golden/stage2/manifest.json)
  build/P5-T01.4.3-negative/                copy of build/P5-T01.4/*.8xv with ONE ternary code flipped in ECSW00
                                            (layer 0 wq, output row 0, input 0). Negative control: must change a hash.
The flipped slot is the first 2-bit slot of the first packed weight byte (byte offset 4, after the magic).
"""

import json
import shutil
from pathlib import Path

from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_MANIFEST_PATH = REPOSITORY_ROOT / "golden/stage2/manifest.json"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.4"
NEGATIVE_CONTROL_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.4.3-negative"
GENERATION_STEPS = 32
FIRST_PACKED_WEIGHT_BYTE_OFFSET = 4
MATRIX_APPVAR_TO_FLIP = "ECSW00"


def build_golden_generation_bytes(manifest: dict) -> bytes:
    """int32 LE logits hash per step (32 values), then int32 LE token per step (32 values)."""
    hashes = manifest["golden_logits_fnv1a32_per_position"][:GENERATION_STEPS]
    tokens = manifest["golden_token_ids"][:GENERATION_STEPS]
    if len(hashes) != GENERATION_STEPS or len(tokens) != GENERATION_STEPS:
        raise ValueError(f"golden manifest has {len(hashes)} hashes and {len(tokens)} tokens, need {GENERATION_STEPS}")
    for hash_value in hashes:
        if not 0 <= hash_value < 2**32:
            raise ValueError(f"golden hash {hash_value} is not a uint32")
    payload = b"".join(value.to_bytes(4, "little") for value in hashes)
    payload += b"".join(value.to_bytes(4, "little") for value in tokens)
    return payload


def flip_first_ternary_code(weight_appvar_payload: bytes) -> bytes:
    """Changes slot 0 of the first packed byte: 0 -> +1, +1 -> 0, -1 -> 0. Never creates the invalid 0b11 slot."""
    payload = bytearray(weight_appvar_payload)
    byte_index = FIRST_PACKED_WEIGHT_BYTE_OFFSET
    slot_value = payload[byte_index] & 3
    if slot_value == 3:
        raise ValueError("first packed slot is already the invalid value 0b11")
    new_slot_value = 1 if slot_value == 0 else 0
    payload[byte_index] = (payload[byte_index] & ~3) | new_slot_value
    if payload[byte_index] == weight_appvar_payload[byte_index]:
        raise ValueError("flip did not change the packed byte")
    return bytes(payload)


def main() -> None:
    manifest = json.loads(GOLDEN_MANIFEST_PATH.read_text())
    convert_raw_bytes_to_archived_appvar(build_golden_generation_bytes(manifest), "S2GOLD", APPVAR_DIRECTORY)

    NEGATIVE_CONTROL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for appvar_path in sorted(APPVAR_DIRECTORY.glob("*.8xv")):
        if appvar_path.stem != MATRIX_APPVAR_TO_FLIP:
            shutil.copy2(appvar_path, NEGATIVE_CONTROL_DIRECTORY / appvar_path.name)
    flipped = flip_first_ternary_code((APPVAR_DIRECTORY / f"{MATRIX_APPVAR_TO_FLIP}.bin").read_bytes())
    convert_raw_bytes_to_archived_appvar(flipped, MATRIX_APPVAR_TO_FLIP, NEGATIVE_CONTROL_DIRECTORY)


if __name__ == "__main__":
    main()

"""P4-T11.4.3: AppVar sets for the S2MIX emulator checks. Host only.

Writes (all archived AppVar files, names as in the program):
  build/P4-T11.5.3/S2GOLD.8xv               32-step golden for the full run (P4-T11.4.4)
  build/P4-T11.4.3/steps8/*.8xv             8-step golden for the positive check (positions 0..7)
  build/P4-T11.4.3/negative8/*.8xv          8-step set with ONE stored INT8 code changed (first INT8 chunk, byte 4, bit 6):
                                            the negative control must change a logits hash
The golden layout is the S2GOLD format of calc/infer_stage2_forward (hashes then tokens, int32 LE).
"""

import json
from pathlib import Path

from compiler.pack_stage2_mixed_into_appvars import build_stage2_mixed_appvars
from compiler.write_stage2_mixed_golden_vectors import SELECTION_PATH, read_int8_matrix_names_from_selection
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_MANIFEST_PATH = REPOSITORY_ROOT / "golden/stage2_mix/manifest.json"
FULL_OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/P4-T11.5.3"
CHECK_DIRECTORY = REPOSITORY_ROOT / "build/P4-T11.4.3"
CHECK_STEPS = 8
FLIPPED_BYTE_OFFSET = 4
FLIPPED_BIT_MASK = 0x40  # bit 6 (64 codes). A low-bit flip (1 code) vanished in the Q16 requantization (E027 check)


def build_golden_generation_bytes(manifest: dict, number_of_steps: int) -> bytes:
    """DUPLICATE_OF: calc/infer_stage2_forward/make_stage2_generation_appvars.py:build_golden_generation_bytes"""
    hashes = manifest["golden_logits_fnv1a32_per_position"][:number_of_steps]
    tokens = manifest["golden_token_ids"][:number_of_steps]
    if len(hashes) != number_of_steps or len(tokens) != number_of_steps:
        raise ValueError(f"golden manifest has {len(hashes)} hashes and {len(tokens)} tokens, need {number_of_steps}")
    return b"".join(value.to_bytes(4, "little") for value in hashes + tokens)


def write_appvar_set(appvars: dict, golden_payload: bytes, output_directory: Path) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    for stale_file in output_directory.glob("*.8xv"):  # leftovers of an older matrix set would be sent to CEmu
        stale_file.unlink()
    for name, payload in appvars.items():
        convert_raw_bytes_to_archived_appvar(payload, name, output_directory)
    convert_raw_bytes_to_archived_appvar(golden_payload, "S2GOLD", output_directory)


def main() -> None:
    manifest = json.loads(GOLDEN_MANIFEST_PATH.read_text())
    int8_matrix_names = read_int8_matrix_names_from_selection(SELECTION_PATH)
    appvars, _ = build_stage2_mixed_appvars(int8_matrix_names)
    full_golden = build_golden_generation_bytes(manifest, 32)
    check_golden = build_golden_generation_bytes(manifest, CHECK_STEPS)

    write_appvar_set(appvars, full_golden, FULL_OUTPUT_DIRECTORY)
    write_appvar_set(appvars, check_golden, CHECK_DIRECTORY / "steps8")

    flipped_appvar_name = min(name for name in appvars if name.startswith("ECI"))  # first INT8 chunk
    flipped = dict(appvars)
    payload = bytearray(flipped[flipped_appvar_name])
    payload[FLIPPED_BYTE_OFFSET] ^= FLIPPED_BIT_MASK
    flipped[flipped_appvar_name] = bytes(payload)
    write_appvar_set(flipped, check_golden, CHECK_DIRECTORY / "negative8")
    print("written: full 32-step set, 8-step set, negative 8-step set")


if __name__ == "__main__":
    main()

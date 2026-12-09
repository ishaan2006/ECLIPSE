"""P5-T01.3.3 emulator check: program S2OPS runs Stage 2 rmsnorm, rope, softmax and silu in headless CEmu.

Pass criteria: each op has zero mismatching values and the FNV-1a 32 hash of its produced outputs equals the host hash
in golden/stage2_ops/manifest.json. Labels: CEmu-standin-rom. Marker: emulator.
"""

import json
from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/infer_stage2_ops/bin/S2OPS.8xp"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.3.3"
MANIFEST_PATH = APPVAR_DIRECTORY / "manifest.json"
GOLDEN_OP_MANIFEST_PATH = REPOSITORY_ROOT / "golden/stage2_ops/manifest.json"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 900_000
RESULT_ENTRY_BY_OP_FILE = {
    "rmsnorm_expected_output_q16_int32.bin": "rms_fnv1a32",
    "rope_expected_output_q16_int32.bin": "rope_fnv1a32",
    "softmax_expected_output_q16_int32.bin": "smax_fnv1a32",
    "silu_expected_output_q16_int32.bin": "silu_fnv1a32",
}

pytestmark = pytest.mark.emulator


def test_stage2_rmsnorm_rope_softmax_and_silu_are_bit_exact_in_cemu(tmp_path):
    required_paths = [DEFAULT_CEMU_HEADLESS_PATH, STAND_IN_ROM_PATH, PROGRAM_PATH, MANIFEST_PATH, GOLDEN_OP_MANIFEST_PATH]
    if not all(path.is_file() for path in required_paths):
        pytest.skip("needs cemu-headless, the stand-in ROM, bin/S2OPS.8xp and build/P5-T01.3.3")
    manifest = json.loads(MANIFEST_PATH.read_text())
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=tmp_path / "s2ops_run",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=sorted(APPVAR_DIRECTORY.glob("*.8xv")),
    )
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    for mismatch_entry in ("rms_mism", "rope_mism", "smax_mism", "silu_mism"):
        assert entries[mismatch_entry] == 0, f"{mismatch_entry}: mismatch against the host reference"
    for op_file, result_entry in RESULT_ENTRY_BY_OP_FILE.items():
        assert entries[result_entry] == manifest["per_op_fnv1a32"][op_file], f"{result_entry}: hash differs from host"

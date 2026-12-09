"""P3-T05.4.1 emulator check: program LLOPT runs stories260K rmsnorm and int8 matmul in headless CEmu.

Pass criteria (manual P3-T05.4, op level): zero mismatches for rmsnorm, Wq and W1 on all four cases, and the FNV-1a 32
hash of the produced outputs equal to the host hash in build/P3-T05.4.1/manifest.json. Labels: CEmu-standin-rom.
Marker: emulator. Needs the stand-in ROM, cemu-headless, calc/llama_op_test_rmsnorm_matmul/bin/LLOPT.8xp and the
AppVars in build/P3-T05.4.1 (made with make_llama_op_appvars.py).
"""

import json
from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/llama_op_test_rmsnorm_matmul/bin/LLOPT.8xp"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P3-T05.4.1"
MANIFEST_PATH = APPVAR_DIRECTORY / "manifest.json"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 900_000

pytestmark = pytest.mark.emulator


def test_rmsnorm_and_int8_matmul_are_bit_exact_in_cemu(tmp_path):
    required_paths = [DEFAULT_CEMU_HEADLESS_PATH, STAND_IN_ROM_PATH, PROGRAM_PATH, MANIFEST_PATH]
    if not all(path.is_file() for path in required_paths):
        pytest.skip("needs cemu-headless, the stand-in ROM, bin/LLOPT.8xp and build/P3-T05.4.1 (make_llama_op_appvars.py)")
    manifest = json.loads(MANIFEST_PATH.read_text())
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=tmp_path / "llop_run",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=sorted(APPVAR_DIRECTORY.glob("*.8xv")),
    )
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    assert entries["cases_run"] == len(manifest["token_ids"])
    assert entries["rms_mism"] == 0, "rmsnorm mismatch against the host reference"
    assert entries["wq_mism"] == 0, "Wq matmul mismatch against the host reference"
    assert entries["w1_mism"] == 0, "W1 matmul mismatch against the host reference"
    assert entries["outs_fnv1a32"] == manifest["fnv1a_32_of_expected_bytes"]

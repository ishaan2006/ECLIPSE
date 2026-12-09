"""P3-T05.4.2 emulator check: program LLOP2 runs stories260K rope, softmax, silu and kv store in headless CEmu.

Pass criteria (manual P3-T05.4, op level): zero mismatches for each of the four operations on all four cases, equal
saturated-entry count, and the FNV-1a 32 hash of the produced outputs equal to the host hash in
build/P3-T05.4.2/manifest.json. Labels: CEmu-standin-rom. Marker: emulator.
"""

import json
from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/llama_op_test_rope_softmax_silu_kv/bin/LLOP2.8xp"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P3-T05.4.2"
MANIFEST_PATH = APPVAR_DIRECTORY / "manifest.json"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 900_000

pytestmark = pytest.mark.emulator


def test_rope_softmax_silu_and_kv_store_are_bit_exact_in_cemu(tmp_path):
    required_paths = [DEFAULT_CEMU_HEADLESS_PATH, STAND_IN_ROM_PATH, PROGRAM_PATH, MANIFEST_PATH]
    if not all(path.is_file() for path in required_paths):
        pytest.skip("needs cemu-headless, the stand-in ROM, bin/LLOP2.8xp and build/P3-T05.4.2 (make_llama_op2_appvars.py)")
    manifest = json.loads(MANIFEST_PATH.read_text())
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=tmp_path / "llop2_run",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=sorted(APPVAR_DIRECTORY.glob("*.8xv")),
    )
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    assert entries["cases_run"] == 16
    assert entries["rope_mism"] == 0, "rope mismatch against the host reference"
    assert entries["softmax_mism"] == 0, "softmax mismatch against the host reference"
    assert entries["silu_mism"] == 0, "silu mismatch against the host reference"
    assert entries["kv_mism"] == 0, "kv store mismatch against the host reference"
    assert entries["outs_fnv1a32"] == manifest["fnv1a_32_of_expected_bytes"]

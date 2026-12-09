"""P6-T02.3 emulator check: program ZPMLT runs the INT8 zero-point MLT layer (256 -> 640) in headless CEmu.

Pass criteria: zero mismatching accumulators against ZPGO (build/P6-T02.1), the FNV-1a 32 hash of the accumulators
equals the host hash in build/P6-T02.1/manifest.json, and 31 timed runs are reported in ascending order.
Labels: CEmu-standin-rom. Marker: emulator.
"""

import json
from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/infer_zero_point_mlt_layer/bin/ZPMLT.8xp"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P6-T02.1"
MANIFEST_PATH = APPVAR_DIRECTORY / "manifest.json"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 900_000

pytestmark = pytest.mark.emulator


def test_zero_point_mlt_layer_is_bit_exact_and_timed_in_cemu(tmp_path):
    required_paths = [DEFAULT_CEMU_HEADLESS_PATH, STAND_IN_ROM_PATH, PROGRAM_PATH, MANIFEST_PATH]
    if not all(path.is_file() for path in required_paths):
        pytest.skip("needs cemu-headless, the stand-in ROM, bin/ZPMLT.8xp and build/P6-T02.1")
    manifest = json.loads(MANIFEST_PATH.read_text())
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=tmp_path / "zpmlt",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=sorted(APPVAR_DIRECTORY.glob("*.8xv")),
    )
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    assert entries["zpm_mism"] == 0, "accumulators differ from the host expected values"
    assert entries["zpm_fnv"] == manifest["expected_accumulators_fnv1a32"]
    assert entries["timing_reps"] == 31
    assert 0 < entries["tick_32k_min"] <= entries["tick_32k_med"] <= entries["tick_32k_max"]

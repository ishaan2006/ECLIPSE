"""P5-T01.3.2 emulator check: program S2LUTOP runs the Stage 2 ternary LUT dense layer (layer0.w1) in headless CEmu.

Pass criteria: the golden run has zero mismatching outputs and the FNV-1a 32 hash of the produced outputs equals the
host hash in golden/stage2_ops. Negative control: the run with one ternary code flipped in LTOPW must report at
least one mismatch and a different hash (the control is rejected). Labels: CEmu-standin-rom. Marker: emulator.
"""

import json
from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/infer_stage2_ternary_ops/bin/S2LUTOP.8xp"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.3.2"
NEGATIVE_APPVAR_DIRECTORY = APPVAR_DIRECTORY / "negative"
MANIFEST_PATH = APPVAR_DIRECTORY / "manifest.json"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 900_000

pytestmark = pytest.mark.emulator


def _run_lut_program(appvar_directory: Path, work_directory: Path) -> dict:
    return run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=work_directory,
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=sorted(appvar_directory.glob("*.8xv")),
    )


def _skip_unless_built() -> None:
    required_paths = [DEFAULT_CEMU_HEADLESS_PATH, STAND_IN_ROM_PATH, PROGRAM_PATH, MANIFEST_PATH]
    if not all(path.is_file() for path in required_paths):
        pytest.skip("needs cemu-headless, the stand-in ROM, bin/S2LUTOP.8xp and build/P5-T01.3.2")


def test_ternary_lut_layer0_w1_is_bit_exact_in_cemu(tmp_path):
    _skip_unless_built()
    manifest = json.loads(MANIFEST_PATH.read_text())
    result = _run_lut_program(APPVAR_DIRECTORY, tmp_path / "s2lutop_golden")
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    assert entries["lut_outputs"] == 640
    assert entries["lut_mism"] == 0, "ternary LUT output mismatch against the host reference"
    assert entries["outs_fnv1a32"] == manifest["golden_outputs_fnv1a32"]
    assert entries["act_scale_q16"] == manifest["activation_scale_q16"]
    assert entries["timing_reps"] == 31
    assert 0 < entries["tick_32k_min"] <= entries["tick_32k_med"] <= entries["tick_32k_max"]


def test_negative_control_one_flipped_ternary_code_is_rejected_in_cemu(tmp_path):
    _skip_unless_built()
    manifest = json.loads(MANIFEST_PATH.read_text())
    if not (NEGATIVE_APPVAR_DIRECTORY / "LTOPW.8xv").is_file():
        pytest.skip("negative control AppVars missing")
    result = _run_lut_program(NEGATIVE_APPVAR_DIRECTORY, tmp_path / "s2lutop_negative")
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    assert entries["lut_mism"] >= manifest["negative_control"]["reference_outputs_changed"]
    assert entries["outs_fnv1a32"] != manifest["golden_outputs_fnv1a32"]

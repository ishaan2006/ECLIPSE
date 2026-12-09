"""P4-T11.4.3 emulator check: program S2MX8 (S2MIX built for 8 steps) runs 8 greedy steps of the E024 mix in CEmu.

Pass criteria: zero logits-hash and token mismatches against golden/stage2_mix for positions 0..7.
Negative control: one stored INT8 code flipped (first INT8 chunk, byte 4); the run must report at least one logits-hash mismatch.
Labels: CEmu-standin-rom. Marker: emulator. Build first: make -C calc/infer_stage2_mixed_forward MIX_STEPS=8.
"""

from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/infer_stage2_mixed_forward/bin/S2MX8.8xp"
CHECK_DIRECTORY = REPOSITORY_ROOT / "build/P4-T11.4.3"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 3_600_000
CHECK_STEPS = 8

pytestmark = pytest.mark.emulator


def _run_check(appvar_directory: Path, work_directory: Path) -> dict:
    return run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=work_directory,
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=sorted(appvar_directory.glob("*.8xv")),
    )


def _skip_unless_built(appvar_directory: Path) -> None:
    if not all(path.is_file() for path in (DEFAULT_CEMU_HEADLESS_PATH, STAND_IN_ROM_PATH, PROGRAM_PATH)):
        pytest.skip("needs cemu-headless, the stand-in ROM and bin/S2MX8.8xp (make MIX_STEPS=8)")
    if not appvar_directory.is_dir():
        pytest.skip("needs build/P4-T11.4.3 (make_mixed_appvars_for_cemu.py)")


def test_mixed_forward_8_steps_match_golden_in_cemu(tmp_path):
    _skip_unless_built(CHECK_DIRECTORY / "steps8")
    result = _run_check(CHECK_DIRECTORY / "steps8", tmp_path / "mix8_run")
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    assert entries["gen_steps"] == CHECK_STEPS
    assert entries["hash_mism"] == 0, "logits hash differs from the mixed golden at some step"
    assert entries["token_mism"] == 0
    assert entries["first_mism_step"] == CHECK_STEPS


def test_negative_control_flipped_int8_code_is_detected_in_cemu(tmp_path):
    _skip_unless_built(CHECK_DIRECTORY / "negative8")
    result = _run_check(CHECK_DIRECTORY / "negative8", tmp_path / "mix8_negative_run")
    assert result["run_status"] == "COMPLETE", result
    assert result["entries"]["hash_mism"] > 0, "the flipped INT8 code was not detected"

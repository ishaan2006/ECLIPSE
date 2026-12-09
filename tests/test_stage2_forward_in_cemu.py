"""P5-T01.4.2 / P5-T01.4.3 emulator check: program S2FWD runs 32 greedy tokens from BOS in headless CEmu.

Pass criteria: zero logits-hash mismatches and zero token mismatches against golden/stage2 (per step), and
first_mism_step equals 32 (no mismatch). Labels: CEmu-standin-rom. Marker: emulator. One run takes about 75 emulated minutes.
"""

from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/infer_stage2_forward/bin/S2FWD.8xp"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.4"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 7_200_000
GENERATION_STEPS = 32

pytestmark = pytest.mark.emulator


def test_stage2_32_greedy_tokens_match_host_in_cemu(tmp_path):
    required_paths = [DEFAULT_CEMU_HEADLESS_PATH, STAND_IN_ROM_PATH, PROGRAM_PATH]
    if not all(path.is_file() for path in required_paths) or not APPVAR_DIRECTORY.is_dir():
        pytest.skip("needs cemu-headless, the stand-in ROM, bin/S2FWD.8xp and build/P5-T01.4")
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=tmp_path / "s2fwd_run",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=sorted(APPVAR_DIRECTORY.glob("*.8xv")),
    )
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    assert entries["gen_steps"] == GENERATION_STEPS
    assert entries["hash_mism"] == 0, "logits hash differs from host at some step"
    assert entries["token_mism"] == 0, "greedy token differs from host at some step"
    assert entries["first_mism_step"] == GENERATION_STEPS, "a step mismatched"

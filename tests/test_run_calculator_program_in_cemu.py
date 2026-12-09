"""Emulator tests for tools/run_calculator_program_in_cemu.py (marker: emulator; run with `make -C tests emulator`)."""
from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import (
    DEFAULT_CEMU_HEADLESS_PATH,
    CycleBudgetExceededError,
    run_calculator_program_in_cemu,
)

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
SELFTEST_PROGRAM_PATH = REPOSITORY_ROOT / "calc/result_block_selftest/bin/ERSTEST.8xp"
LAUNCH_SELFTEST_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"

pytestmark = pytest.mark.emulator


def skip_unless_emulator_prerequisites_exist():
    if not DEFAULT_CEMU_HEADLESS_PATH.is_file():
        pytest.skip("cemu-headless not built; run tools/eclipse_cemu_runner/build_cemu_headless.sh")
    if not STAND_IN_ROM_PATH.is_file():
        pytest.skip("stand-in ROM missing at eclipse_private/calculator.rom")
    if not SELFTEST_PROGRAM_PATH.is_file():
        pytest.skip("self-test program not built; run make in calc/result_block_selftest")


def test_selftest_program_reports_complete_result_block(tmp_path):
    skip_unless_emulator_prerequisites_exist()
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [SELFTEST_PROGRAM_PATH],
        LAUNCH_SELFTEST_KEY_SEQUENCE,
        work_directory=tmp_path,
        rom_label="CEmu-standin-rom",
    )
    assert result["run_status"] == "COMPLETE"
    assert result["entries"]["test_value"] == 12345
    assert result["entries"]["struct_bytes"] == 1326
    assert result["measurement_source"] == "CEmu-standin-rom"
    assert "python=0" in result["cemu_status_line"]


def test_cycle_budget_exceeded_fails_fast_with_screenshot(tmp_path):
    skip_unless_emulator_prerequisites_exist()
    # "clear" never starts the program, so no result block is ever written and the budget must trip.
    with pytest.raises(CycleBudgetExceededError, match="cycle budget"):
        run_calculator_program_in_cemu(
            STAND_IN_ROM_PATH,
            [SELFTEST_PROGRAM_PATH],
            "clear",
            work_directory=tmp_path,
            boot_milliseconds=3000,
            slice_milliseconds=1000,
            max_emulated_milliseconds=4500,
        )
    assert (tmp_path / "timeout_screen.bmp").is_file()

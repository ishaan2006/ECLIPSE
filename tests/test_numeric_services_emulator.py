"""[CEmu-standin-rom] Emulator test for Lane I Numeric Services component."""
from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import (
    DEFAULT_CEMU_HEADLESS_PATH,
    run_calculator_program_in_cemu,
)

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
NUMERIC_PROGRAM_PATH = REPOSITORY_ROOT / "calc/numeric_services/bin/S3NUMSVC.8xp"
LAUNCH_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"

pytestmark = pytest.mark.emulator


def test_numeric_services_in_cemu(tmp_path: Path):
    if not DEFAULT_CEMU_HEADLESS_PATH.is_file():
        pytest.skip("cemu-headless binary missing")
    if not STAND_IN_ROM_PATH.is_file():
        pytest.skip("stand-in ROM missing")
    if not NUMERIC_PROGRAM_PATH.is_file():
        pytest.skip("numeric services program missing")

    res = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [NUMERIC_PROGRAM_PATH],
        LAUNCH_KEY_SEQUENCE,
        work_directory=tmp_path,
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=15000,
    )
    assert res["run_status"] == "COMPLETE"
    assert res["entries"]["num_passed"] == 14
    assert res["entries"]["num_total"] == 14
    assert res["measurement_source"] == "CEmu-standin-rom"

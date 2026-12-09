"""P5-T03 emulator check: the ECLIPSE launcher menu records the chosen entry in headless CEmu.

Pass criteria: key 2 records chosen_entry 2; the clear key records chosen_entry 0; both runs report four menu entries.
The menu cannot start the other programs (the toolchain has no launch call), so this checks the choice only.
Labels: CEmu-standin-rom. Marker: emulator.
"""

from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/eclipse_launcher/bin/ECLIPSE.8xp"
LAUNCH_THEN_WAIT_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter,delay:600"
EMULATED_MILLISECOND_BUDGET = 600_000

pytestmark = pytest.mark.emulator


@pytest.mark.parametrize(
    ("key_pressed_at_menu", "expected_chosen_entry"),
    [("2", 2), ("clear", 0)],
)
def test_launcher_records_chosen_entry_in_cemu(tmp_path, key_pressed_at_menu, expected_chosen_entry):
    required_paths = [DEFAULT_CEMU_HEADLESS_PATH, STAND_IN_ROM_PATH, PROGRAM_PATH]
    if not all(path.is_file() for path in required_paths):
        pytest.skip("needs cemu-headless, the stand-in ROM and bin/ECLIPSE.8xp")
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        f"{LAUNCH_THEN_WAIT_KEY_SEQUENCE},{key_pressed_at_menu}",
        work_directory=tmp_path / f"launcher_{key_pressed_at_menu}",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
    )
    assert result["run_status"] == "COMPLETE", result
    assert result["entries"]["menu_entries"] == 4
    assert result["entries"]["chosen_entry"] == expected_chosen_entry

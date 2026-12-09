"""P1-T03 emulator check: NOPBNCH (1000 NOPs) measured by the shared protocol in headless CEmu (marker: emulator)."""
from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
NOP_BENCHMARK_PATH = REPOSITORY_ROOT / "calc/bench_nop_loop_1000/bin/NOPBNCH.8xp"
LAUNCH_NOP_BENCHMARK_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"

pytestmark = pytest.mark.emulator


def test_nop_loop_median_is_stable_across_repeated_runs(tmp_path):
    if not (DEFAULT_CEMU_HEADLESS_PATH.is_file() and STAND_IN_ROM_PATH.is_file() and NOP_BENCHMARK_PATH.is_file()):
        pytest.skip("needs cemu-headless, the stand-in ROM and a built calc/bench_nop_loop_1000")
    medians_cycles = []
    for repetition_index in range(3):
        result = run_calculator_program_in_cemu(
            STAND_IN_ROM_PATH,
            [NOP_BENCHMARK_PATH],
            LAUNCH_NOP_BENCHMARK_KEY_SEQUENCE,
            work_directory=tmp_path / f"run_{repetition_index}",
            rom_label="CEmu-standin-rom",
        )
        assert result["run_status"] == "COMPLETE"
        medians_cycles.append(result["entries"]["nop1000_med"])
    # 1000 NOPs plus loop control cannot cost less than one cycle per iteration or more than 200 per iteration.
    assert 1000 <= min(medians_cycles) and max(medians_cycles) <= 200_000
    spread_percent = 100 * (max(medians_cycles) - min(medians_cycles)) / min(medians_cycles)
    assert spread_percent <= 1.0, f"median spread {spread_percent:.3f}% across runs: {medians_cycles}"

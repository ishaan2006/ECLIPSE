"""P2-T04 emulator check: program MLPINF runs the INT8 MNIST MLP on 1000 test images in headless CEmu.

Pass criteria (manual P2-T04): bit-exact logits against the host integer reference on all 1000 images (L2), the
golden 100 cases included, matching FNV-1a 32 hash and correct-classification count, and a recorded median
cycle count per inference (L3). Labels: CEmu-standin-rom. Marker: emulator. Needs the stand-in ROM, cemu-headless,
calc/infer_mnist_int8_mlp/bin/MLPINF.8xp and the AppVars in build/P2-T04 (make them with make_mlp_appvars.py).
"""

import json
from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/infer_mnist_int8_mlp/bin/MLPINF.8xp"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P2-T04"
MANIFEST_PATH = APPVAR_DIRECTORY / "manifest.json"
LAUNCH_MLP_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 900_000

pytestmark = pytest.mark.emulator


def test_mlp_program_is_bit_exact_on_all_1000_images_in_cemu(tmp_path):
    required_paths = [DEFAULT_CEMU_HEADLESS_PATH, STAND_IN_ROM_PATH, PROGRAM_PATH, MANIFEST_PATH]
    if not all(path.is_file() for path in required_paths):
        pytest.skip("needs cemu-headless, the stand-in ROM, bin/MLPINF.8xp and build/P2-T04 (make_mlp_appvars.py)")
    manifest = json.loads(MANIFEST_PATH.read_text())
    appvar_paths = sorted(APPVAR_DIRECTORY.glob("*.8xv"))
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        LAUNCH_MLP_PROGRAM_KEY_SEQUENCE,
        work_directory=tmp_path / "mlp_run",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=appvar_paths,
    )
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    assert entries["golden100_mism"] == 0, "bit mismatch on the 100 golden cases"
    assert entries["all1000_mism"] == 0, f"bit mismatch; first differing image {entries['first_mism_idx']}"
    assert entries["correct_1000"] == manifest["host_reference_correct_count_1000"]
    assert entries["logits_fnv1a32"] == manifest["host_fnv1a_32_of_all_logits_bytes"]
    cycles_median = entries["mlp_inf1_med"]
    assert 1_000_000 <= cycles_median <= 100_000_000, f"implausible cycles per inference: {cycles_median}"

"""P4-T01 emulator check: COMPMLP (generic runner) runs the model compiled by compiler/eclipse_compile.py.

Pass criteria: bit-exact logits on all 1000 test images against the same golden vectors that MLPINF uses
(build/P2-T04), the same correct count and the same logits hash as the hand-written MLPINF program. Label:
CEmu-standin-rom. Marker: emulator. Needs cemu-headless, the stand-in ROM, bin/COMPMLP.8xp and both build folders
(compiler/eclipse_compile.py writes build/P4-T01; make_mlp_appvars.py writes build/P2-T04).
"""

import json
from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/eclipse_compiled_dense_int8/bin/COMPMLP.8xp"
COMPILED_BUILD_DIRECTORY = REPOSITORY_ROOT / "build/P4-T01/mnist_int8_mlp"
TEST_VECTOR_DIRECTORY = REPOSITORY_ROOT / "build/P2-T04"
MANIFEST_PATH = TEST_VECTOR_DIRECTORY / "manifest.json"
TEST_VECTOR_APPVAR_NAMES = ["MLPI1", "MLPI2", "MLPI3", "MLPI4", "MLPLBL", "MLPGOU"]
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 900_000

pytestmark = pytest.mark.emulator


def test_compiled_mlp_is_bit_exact_on_all_1000_images_in_cemu(tmp_path):
    required_paths = [
        DEFAULT_CEMU_HEADLESS_PATH,
        STAND_IN_ROM_PATH,
        PROGRAM_PATH,
        COMPILED_BUILD_DIRECTORY / "ECLWGT.8xv",
        MANIFEST_PATH,
    ]
    if not all(path.is_file() for path in required_paths):
        pytest.skip("needs cemu-headless, the stand-in ROM, bin/COMPMLP.8xp, build/P4-T01 and build/P2-T04")
    manifest = json.loads(MANIFEST_PATH.read_text())
    archive_paths = [COMPILED_BUILD_DIRECTORY / "ECLWGT.8xv"] + [
        TEST_VECTOR_DIRECTORY / f"{name}.8xv" for name in TEST_VECTOR_APPVAR_NAMES
    ]
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=tmp_path / "compiled_mlp_run",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=archive_paths,
    )
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    assert entries["golden100_mism"] == 0, "bit mismatch on the 100 golden cases"
    assert entries["all1000_mism"] == 0, f"bit mismatch; first differing image {entries['first_mism_idx']}"
    assert entries["correct_1000"] == manifest["host_reference_correct_count_1000"]
    assert entries["logits_fnv1a32"] == manifest["host_fnv1a_32_of_all_logits_bytes"]

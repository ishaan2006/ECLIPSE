"""P2-T06: program LGNINF (logic gate network, byte variant) in headless CEmu, checked against the frozen golden cases.

Pass criteria: bit-exact class counts on the 100 golden images (L2), a matching FNV-1a 32 hash of the counts, and a
recorded median cycle count for one image (L3). Labels: CEmu-standin-rom. The emulator test (marker emulator) needs
the stand-in ROM, cemu-headless, calc/infer_logic_gate_network/bin/LGNINF.8xp and build/P2-T06 (make_lgn_appvars.py).
"""

import json
import re
from pathlib import Path

import pytest

from reference.fnv1a_32 import fnv1a_32
from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
PROGRAM_SOURCE_PATH = REPOSITORY_ROOT / "calc/infer_logic_gate_network/src/main.c"
GATE_FILE_PATH = REPOSITORY_ROOT / "models/mnist_logic_gate_network/mnist_logic_gate_network.gates.bin"
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
BYTE_PROGRAM_PATH = REPOSITORY_ROOT / "calc/infer_logic_gate_network/bin/LGNINF.8xp"
BITSLICED_PROGRAM_PATH = REPOSITORY_ROOT / "calc/infer_logic_gate_network/bin/LGNBIT.8xp"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P2-T06"
MANIFEST_PATH = APPVAR_DIRECTORY / "manifest.json"
GOLDEN_DIRECTORY = REPOSITORY_ROOT / "models/mnist_logic_gate_network/golden"
GOLDEN_MANIFEST_PATH = GOLDEN_DIRECTORY / "manifest.json"
GOLDEN_COUNTS_PATH = GOLDEN_DIRECTORY / "class_true_counts_uint16_le_100x10.bin"
LAUNCH_GATE_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"


def test_start_up_check_constant_matches_frozen_gate_table():
    source_text = PROGRAM_SOURCE_PATH.read_text()
    match = re.search(r"first_gate_record_from_frozen_table\[GATE_RECORD_BYTES\] = \{([\d, ]+)\}", source_text)
    assert match is not None
    program_bytes = [int(value) for value in match.group(1).split(",")]
    assert list(GATE_FILE_PATH.read_bytes()[: len(program_bytes)]) == program_bytes


@pytest.mark.emulator
@pytest.mark.parametrize(
    ("program_path", "timing_record_name_prefix", "images_per_timed_run"),
    [(BYTE_PROGRAM_PATH, "lgn_inf1", 1), (BITSLICED_PROGRAM_PATH, "lgn_grp8", 8)],
    ids=["byte_variant", "bit_sliced_variant"],
)
def test_gate_network_program_is_bit_exact_on_golden_images_in_cemu(
    tmp_path, program_path, timing_record_name_prefix, images_per_timed_run
):
    required_paths = [DEFAULT_CEMU_HEADLESS_PATH, STAND_IN_ROM_PATH, program_path, MANIFEST_PATH, GOLDEN_MANIFEST_PATH]
    if not all(path.is_file() for path in required_paths):
        pytest.skip("needs cemu-headless, the stand-in ROM, the built program and build/P2-T06 (make_lgn_appvars.py)")
    golden_manifest = json.loads(GOLDEN_MANIFEST_PATH.read_text())
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [program_path],
        LAUNCH_GATE_PROGRAM_KEY_SEQUENCE,
        work_directory=tmp_path / "lgn_run",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=900_000,
        archive_files_to_send=sorted(APPVAR_DIRECTORY.glob("*.8xv")),
    )
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    assert entries["golden100_mism"] == 0, f"bit mismatch; first differing image {entries['first_mism_img']}"
    assert entries["counts_fnv1a32"] == fnv1a_32(GOLDEN_COUNTS_PATH.read_bytes()), "class counts hash differs"
    assert entries["last_pred_class"] == golden_manifest["predicted_classes"][-1], "predicted class of image 99 differs"
    cycles_per_image = entries[f"{timing_record_name_prefix}_med"] // images_per_timed_run
    assert 1_000_000 <= cycles_per_image <= 2_000_000_000

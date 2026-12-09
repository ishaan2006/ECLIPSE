"""P3-T05.4.4 and P3-T05.4.5 emulator check: program LLAMAI decodes 32 tokens greedily from BOS in headless CEmu.

Pass criteria: all 32 generated token IDs equal the frozen golden greedy path (P3-T05.4.5 acceptance), every
position's 512 logits hash to the host FNV-1a 32 value (P3-T05.4.4 acceptance, per position), and the FNV-1a 32 of the
generated token IDs equals build/P3-T05.4.4/manifest.json. Labels: CEmu-standin-rom. Marker: emulator.
Needs bin/LLAMAI.8xp, build/P3-T05.4.3 (packer output) and build/P3-T05.4.4 (make_llama_forward_appvars.py).
"""

import json
from pathlib import Path

import pytest

from reference.stories260k_text_decode import text_checksum_for_token_ids
from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/infer_llama_stories260k/bin/LLAMAI.8xp"
PACKER_DIRECTORY = REPOSITORY_ROOT / "build/P3-T05.4.3"
GOLDEN_DIRECTORY = REPOSITORY_ROOT / "build/P3-T05.4.4"
MANIFEST_PATH = GOLDEN_DIRECTORY / "manifest.json"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 3_600_000

pytestmark = pytest.mark.emulator


def test_greedy_decoding_matches_golden_path_and_logit_hashes_in_cemu(tmp_path):
    weight_chunks = sorted(PACKER_DIRECTORY.glob("LLW*.8xv"))
    required_paths = [DEFAULT_CEMU_HEADLESS_PATH, STAND_IN_ROM_PATH, PROGRAM_PATH, MANIFEST_PATH]
    if not all(path.is_file() for path in required_paths) or len(weight_chunks) != 5:
        pytest.skip("needs cemu-headless, the stand-in ROM, bin/LLAMAI.8xp, build/P3-T05.4.3 and build/P3-T05.4.4")
    manifest = json.loads(MANIFEST_PATH.read_text())
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=tmp_path / "llama_greedy_run",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=weight_chunks + [PACKER_DIRECTORY / "LLTOK.8xv"] + sorted(GOLDEN_DIRECTORY.glob("*.8xv")),
    )
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    assert entries["positions_run"] == manifest["greedy_positions"]
    assert entries["token_mism"] == 0, f"first differing position {entries['first_mism_pos']}"
    assert entries["logit_hash_mism"] == 0, "per-position logit hash differs from the host"
    assert entries["tokens_fnv1a32"] == manifest["fnv1a_32_of_generated_token_ids"]
    tokenizer_blob = (PACKER_DIRECTORY / "LLTOK.bin").read_bytes()
    assert entries["tokenizer_bytes"] == len(tokenizer_blob)
    expected_text_byte_count, expected_text_hash = text_checksum_for_token_ids(
        tokenizer_blob, manifest["generated_token_ids"]
    )
    assert entries["text_bytes"] == expected_text_byte_count
    assert entries["text_fnv1a32"] == expected_text_hash, "on-screen text bytes differ from the host decode"

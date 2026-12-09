"""P5-T02.2 emulator check: program S2TOK encodes 20 golden prompts with the integer BPE encoder in headless CEmu.

Pass criteria: zero prompts whose token IDs differ from the SentencePiece oracle, first_mism_idx equal to 20 (none),
tokens_total equal to the golden token count, and token_fnv1a32 equal to the host hash in
golden/stage2_tokenizer/manifest.json. Labels: CEmu-standin-rom. Marker: emulator.
"""

import json
from pathlib import Path

import pytest

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/infer_stage2_tokenizer/bin/S2TOK.8xp"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P5-T02"
GOLDEN_MANIFEST_PATH = REPOSITORY_ROOT / "golden/stage2_tokenizer/manifest.json"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 3_600_000
PROMPT_COUNT = 20

pytestmark = pytest.mark.emulator


def test_stage2_integer_bpe_encoder_matches_sentencepiece_in_cemu(tmp_path):
    required_paths = [DEFAULT_CEMU_HEADLESS_PATH, STAND_IN_ROM_PATH, PROGRAM_PATH, GOLDEN_MANIFEST_PATH]
    if not all(path.is_file() for path in required_paths) or not APPVAR_DIRECTORY.is_dir():
        pytest.skip("needs cemu-headless, the stand-in ROM, bin/S2TOK.8xp and build/P5-T02")
    manifest = json.loads(GOLDEN_MANIFEST_PATH.read_text())
    expected_tokens_total = sum(len(prompt["token_ids"]) for prompt in manifest["prompts"])
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=tmp_path / "s2tok_run",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=sorted(APPVAR_DIRECTORY.glob("*.8xv")),
    )
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    assert entries["prompt_count"] == PROMPT_COUNT
    assert entries["mismatch_count"] == 0, "a prompt encodes differently from SentencePiece"
    assert entries["first_mism_idx"] == PROMPT_COUNT, "a prompt mismatched"
    assert entries["tokens_total"] == expected_tokens_total
    assert entries["token_fnv1a32"] == manifest["token_ids_fnv1a32_all_prompts_uint16_le"]

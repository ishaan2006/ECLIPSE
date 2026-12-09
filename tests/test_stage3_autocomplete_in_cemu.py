"""S3-T13 host and CEmu tests for Stage 3 dictionary autocomplete (`S3ACO.8xv`, `S3ACG.8xv`, `S3AUTO.8xp`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reference.stage3_autocomplete_reference import (
    NO_SUGGESTION_INDEX,
    build_autocomplete_table_from_texts,
    pack_autocomplete_table_bytes,
    unpack_autocomplete_table_bytes,
)
from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/stage3_autocomplete/bin/S3AUTO.8xp"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/S3-T13"
GOLDEN_MANIFEST_PATH = REPOSITORY_ROOT / "golden/stage3_autocomplete/manifest.json"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 1_200_000
EXPECTED_CASE_COUNT = 100
EXPECTED_WORD_COUNT = 2500


def test_autocomplete_reference_pack_unpack_and_lookup_on_hand_corpus() -> None:
    chat = ["what is your name", "my name is sam", "what can you do", "use ste mode"]
    stories = ["the cat sat on the mat", "the dog ran in the park"]
    table = build_autocomplete_table_from_texts(chat, stories, target_word_count=12)
    payload = pack_autocomplete_table_bytes(table)
    unpacked = unpack_autocomplete_table_bytes(payload)
    assert unpacked == table

    wh_indices = table.lookup_suggestions("wh", "")
    assert wh_indices[0] == table.words.index("what")
    assert wh_indices[1] == NO_SUGGESTION_INDEX

    after_my = table.lookup_suggestions("", "my")
    assert after_my[0] == table.words.index("name")

    bar = table.format_bar_labels(wh_indices)
    assert bar[0] == "Y=:WHAT"
    assert bar[1] == "WIN:-"


def test_golden_autocomplete_manifest_matches_packed_appvar_if_built() -> None:
    if not GOLDEN_MANIFEST_PATH.is_file():
        pytest.skip("needs golden/stage3_autocomplete/manifest.json")
    manifest = json.loads(GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["word_count"] == EXPECTED_WORD_COUNT
    assert manifest["case_count"] == EXPECTED_CASE_COUNT
    assert len(manifest["cases"]) == EXPECTED_CASE_COUNT


@pytest.mark.emulator
def test_stage3_autocomplete_matches_100_golden_prefixes_in_cemu(tmp_path: Path) -> None:
    required_paths = [DEFAULT_CEMU_HEADLESS_PATH, STAND_IN_ROM_PATH, PROGRAM_PATH, GOLDEN_MANIFEST_PATH]
    if not all(path.is_file() for path in required_paths) or not APPVAR_DIRECTORY.is_dir():
        pytest.skip("needs cemu-headless, the stand-in ROM, bin/S3AUTO.8xp and build/S3-T13")
    manifest = json.loads(GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8"))
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=tmp_path / "s3auto_run",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=sorted(APPVAR_DIRECTORY.glob("*.8xv")),
    )
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    assert entries["case_count"] == EXPECTED_CASE_COUNT
    assert entries["word_count"] == EXPECTED_WORD_COUNT
    assert entries["mismatch_count"] == 0
    assert entries["first_mism_idx"] == EXPECTED_CASE_COUNT
    assert entries["sugg_fnv1a32"] == manifest["suggestions_fnv1a32_uint16_le"]
    assert entries["bar_fnv1a32"] == manifest["bar_labels_fnv1a32_ascii"]

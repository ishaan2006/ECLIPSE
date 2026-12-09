"""S3-T07 host and emulator checks for Stage 3 tok_v1 integer BPE encode and decode."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reference.stage2_bpe_integer_reference import (
    STAGE3_SPECIAL_TOKENS,
    BytePairVocabularyEntry,
    decode_token_ids_with_integer_bpe,
    encode_text_into_token_ids_with_integer_bpe,
    load_vocabulary_entries_from_sentencepiece_model,
)
from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/infer_stage3_tokenizer/bin/S3TOK.8xp"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/S3-T07"
GOLDEN_MANIFEST_PATH = REPOSITORY_ROOT / "golden/stage3_tokenizer/manifest.json"
TOKENIZER_MODEL_PATH = REPOSITORY_ROOT / "datasets/stage3_tok_v1/tok_v1.model"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 3_600_000
PROMPT_COUNT = 20


def test_special_token_encode_and_decode_on_hand_vocabulary() -> None:
    entries = [BytePairVocabularyEntry(b"", 0)] * 3
    entries += [BytePairVocabularyEntry(token.encode(), 0) for token in STAGE3_SPECIAL_TOKENS]
    entries += [
        BytePairVocabularyEntry("▁".encode(), -10),
        BytePairVocabularyEntry(b"a", -10),
        BytePairVocabularyEntry(b"b", -10),
        BytePairVocabularyEntry(b"ab", -2),
    ]
    text = "<ste><user>ab<bot>a b<end>"
    ids = encode_text_into_token_ids_with_integer_bpe(text, entries, special_tokens=STAGE3_SPECIAL_TOKENS)
    assert decode_token_ids_with_integer_bpe(ids, entries) == text


def test_golden_manifest_prompts_round_trip_on_host_if_model_present() -> None:
    if not (TOKENIZER_MODEL_PATH.is_file() and GOLDEN_MANIFEST_PATH.is_file()):
        pytest.skip("needs datasets/stage3_tok_v1/tok_v1.model")
    manifest = json.loads(GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = load_vocabulary_entries_from_sentencepiece_model(TOKENIZER_MODEL_PATH)
    for item in manifest["prompts"]:
        encoded = encode_text_into_token_ids_with_integer_bpe(
            item["text"], entries, special_tokens=STAGE3_SPECIAL_TOKENS
        )
        assert encoded == item["token_ids"]
        assert decode_token_ids_with_integer_bpe(encoded, entries) == item["text"]


@pytest.mark.emulator
def test_stage3_integer_bpe_encoder_and_decoder_match_in_cemu(tmp_path: Path) -> None:
    required_paths = [DEFAULT_CEMU_HEADLESS_PATH, STAND_IN_ROM_PATH, PROGRAM_PATH, GOLDEN_MANIFEST_PATH]
    if not all(path.is_file() for path in required_paths) or not APPVAR_DIRECTORY.is_dir():
        pytest.skip("needs cemu-headless, the stand-in ROM, bin/S3TOK.8xp and build/S3-T07")
    manifest = json.loads(GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_tokens_total = sum(len(prompt["token_ids"]) for prompt in manifest["prompts"])
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [PROGRAM_PATH],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=tmp_path / "s3tok_run",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=sorted(APPVAR_DIRECTORY.glob("*.8xv")),
    )
    assert result["run_status"] == "COMPLETE", result
    entries = result["entries"]
    assert entries["prompt_count"] == PROMPT_COUNT
    assert entries["mismatch_count"] == 0
    assert entries["decode_mism"] == 0
    assert entries["first_mism_idx"] == PROMPT_COUNT
    assert entries["tokens_total"] == expected_tokens_total
    assert entries["token_fnv1a32"] == manifest["token_ids_fnv1a32_all_prompts_uint16_le"]
    assert entries["decode_fnv1a32"] == manifest["decoded_text_fnv1a32_all_prompts_ascii"]

"""P5-T02.1 host checks: the integer BPE reference matches SentencePiece on the Stage 2 vocabulary.

Pass criteria: identical token IDs on the 20 golden prompts (golden/stage2_tokenizer/manifest.json) and on
200 TinyStories validation stories whose characters are all covered by the vocabulary; tie-break and fail-fast
rules checked on a small hand-made vocabulary.
"""

import json
import sys
from pathlib import Path

import pytest
import sentencepiece as spm

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.stage2_bpe_integer_reference import (
    BytePairVocabularyEntry,
    encode_text_into_token_ids_with_integer_bpe,
    load_vocabulary_entries_from_sentencepiece_model,
)
from train.prepare_tinystories_vocab1024 import read_stories

TOKENIZER_MODEL_PATH = REPOSITORY_ROOT / "datasets/tinystories_vocab1024/tinystories_bpe1024.model"
VALIDATION_TEXT_PATH = REPOSITORY_ROOT / "datasets/tinystories_raw/TinyStoriesV2-GPT4-valid.txt"
GOLDEN_MANIFEST_PATH = REPOSITORY_ROOT / "golden/stage2_tokenizer/manifest.json"
VALIDATION_STORY_COUNT = 200


def make_small_vocabulary(pieces_and_scores):
    """IDs 0 to 2 are controls (empty piece). Pieces start at ID 3."""
    entries = [BytePairVocabularyEntry(b"", 0)] * 3
    entries += [BytePairVocabularyEntry(piece.encode(), score) for piece, score in pieces_and_scores]
    return entries


@pytest.fixture(scope="module")
def stage2_vocabulary_entries():
    if not TOKENIZER_MODEL_PATH.is_file():
        pytest.skip("needs datasets/tinystories_vocab1024 (P4-T04)")
    return load_vocabulary_entries_from_sentencepiece_model(TOKENIZER_MODEL_PATH)


def test_golden_prompts_match_sentencepiece_and_integer_reference(stage2_vocabulary_entries):
    manifest = json.loads(GOLDEN_MANIFEST_PATH.read_text())
    processor = spm.SentencePieceProcessor(model_file=str(TOKENIZER_MODEL_PATH))
    assert len(manifest["prompts"]) == 20
    for prompt in manifest["prompts"]:
        assert processor.encode(prompt["text"], out_type=int) == prompt["token_ids"], prompt["text"]
        assert encode_text_into_token_ids_with_integer_bpe(prompt["text"], stage2_vocabulary_entries) == prompt[
            "token_ids"
        ], prompt["text"]


def test_validation_stories_match_sentencepiece(stage2_vocabulary_entries):
    processor = spm.SentencePieceProcessor(model_file=str(TOKENIZER_MODEL_PATH))
    compared_story_count = 0
    for story_text in read_stories(VALIDATION_TEXT_PATH):
        oracle_token_ids = processor.encode(story_text, out_type=int)
        if 0 in oracle_token_ids:
            continue
        assert encode_text_into_token_ids_with_integer_bpe(story_text, stage2_vocabulary_entries) == oracle_token_ids
        compared_story_count += 1
        if compared_story_count == VALIDATION_STORY_COUNT:
            break
    assert compared_story_count == VALIDATION_STORY_COUNT


def test_equal_scores_merge_the_leftmost_pair_first():
    # "abc": pairs "ab" (position 1) and "bc" (position 2) have equal score; leftmost "ab" merges first, so "bc" never forms.
    vocabulary = make_small_vocabulary([("▁", -10), ("a", -10), ("b", -10), ("c", -10), ("ab", -5), ("bc", -5)])
    pieces = [vocabulary[token_id].piece_utf8_bytes.decode()
              for token_id in encode_text_into_token_ids_with_integer_bpe("abc", vocabulary)]
    assert pieces == ["▁", "ab", "c"]


def test_higher_score_wins_over_leftmost_pair():
    vocabulary = make_small_vocabulary([("▁", -10), ("a", -10), ("b", -10), ("c", -10), ("ab", -5), ("bc", -3)])
    pieces = [vocabulary[token_id].piece_utf8_bytes.decode()
              for token_id in encode_text_into_token_ids_with_integer_bpe("abc", vocabulary)]
    assert pieces == ["▁", "a", "bc"]


def test_character_without_piece_raises_value_error():
    vocabulary = make_small_vocabulary([("▁", -10), ("a", -10)])
    with pytest.raises(ValueError, match="no single-character piece"):
        encode_text_into_token_ids_with_integer_bpe("ab", vocabulary)


def test_duplicate_piece_raises_value_error():
    with pytest.raises(ValueError, match="share the same piece"):
        encode_text_into_token_ids_with_integer_bpe("a", make_small_vocabulary([("a", -1), ("a", -2)]))

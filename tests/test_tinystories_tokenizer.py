"""P4-T04 host checks: TinyStories SentencePiece tokenizer (vocabulary 1024) and the uint16 token files.

Skips when the datasets folder is missing (datasets/ is gitignored; made by train/prepare_tinystories_vocab1024.py).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))

from train.prepare_tinystories_vocab1024 import (
    BEGINNING_OF_STORY_TOKEN_ID,
    END_OF_STORY_TOKEN_ID,
    VALID_TEXT_PATH,
    read_stories,
)

DATASET_DIRECTORY = REPOSITORY_ROOT / "datasets/tinystories_vocab1024"
MODEL_PATH = DATASET_DIRECTORY / "tinystories_bpe1024.model"
MANIFEST_PATH = DATASET_DIRECTORY / "manifest.json"

needs_dataset = pytest.mark.skipif(
    not (MODEL_PATH.is_file() and MANIFEST_PATH.is_file()),
    reason="run train/prepare_tinystories_vocab1024.py first",
)


@needs_dataset
def test_tokenizer_has_vocabulary_1024_and_fixed_special_ids():
    tokenizer = spm.SentencePieceProcessor(model_file=str(MODEL_PATH))
    assert tokenizer.get_piece_size() == 1024
    assert (tokenizer.unk_id(), tokenizer.bos_id(), tokenizer.eos_id()) == (0, 1, 2)


@needs_dataset
def test_round_trip_is_exact_on_20_validation_stories_after_whitespace_collapse():
    tokenizer = spm.SentencePieceProcessor(model_file=str(MODEL_PATH))
    stories = []
    for story_text in read_stories(VALID_TEXT_PATH):
        stories.append(story_text)
        if len(stories) == 20:
            break
    assert len(stories) == 20
    for story_text in stories:
        decoded_text = tokenizer.decode(tokenizer.encode(story_text))
        assert decoded_text == story_text, story_text[:80]


@needs_dataset
def test_validation_token_file_matches_manifest_and_stays_inside_vocabulary():
    manifest = json.loads(MANIFEST_PATH.read_text())
    tokens = np.fromfile(DATASET_DIRECTORY / "valid_tokens_uint16.bin", dtype="<u2")
    assert tokens.size == manifest["valid"]["token_count"]
    assert int(tokens.max()) < 1024
    assert int(np.sum(tokens == BEGINNING_OF_STORY_TOKEN_ID)) == manifest["valid"]["story_count"]
    assert int(np.sum(tokens == END_OF_STORY_TOKEN_ID)) == manifest["valid"]["story_count"]
    assert int(np.sum(tokens == 0)) == manifest["valid"]["unknown_token_count"]

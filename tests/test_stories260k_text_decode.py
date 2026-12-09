"""P3-T05.5 host tests: tokenizer blob decoding for the on-screen text of LLAMAI (reference/stories260k_text_decode.py)."""

from pathlib import Path

import pytest

from reference.fnv1a_32 import fnv1a_32
from reference.stories260k_text_decode import (
    TOKENIZER_TOKEN_COUNT,
    read_tokenizer_entry_offsets,
    screen_bytes_for_token_ids,
)

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
REAL_TOKENIZER_PATH = REPOSITORY_ROOT / "build/P3-T05.4.3/LLTOK.bin"


def make_synthetic_tokenizer_blob() -> bytes:
    entries = []
    for token_index in range(TOKENIZER_TOKEN_COUNT):
        if token_index == 1:
            token_bytes = b"\x01\x7fA"  # one unprintable byte and one printable byte, length 2
        else:
            token_bytes = bytes([ord("a") + token_index % 26]) * (token_index % 3)
        entries.append(bytes([len(token_bytes)]) + token_bytes)
    return b"".join(entries)


def test_fnv1a_32_matches_known_value():
    assert fnv1a_32(b"") == 0x811C9DC5
    assert fnv1a_32(b"a") == 0xE40C292C


def test_offsets_cover_the_whole_synthetic_blob():
    blob = make_synthetic_tokenizer_blob()
    offsets, total_bytes = read_tokenizer_entry_offsets(blob)
    assert len(offsets) == TOKENIZER_TOKEN_COUNT
    assert total_bytes == len(blob)
    assert offsets[0] == 0


def test_unprintable_bytes_become_question_marks():
    blob = make_synthetic_tokenizer_blob()
    assert screen_bytes_for_token_ids(blob, [1]) == b"??A"


def test_empty_tokens_contribute_nothing():
    blob = make_synthetic_tokenizer_blob()
    assert screen_bytes_for_token_ids(blob, [0, 3, 0]) == screen_bytes_for_token_ids(blob, [3])


def test_out_of_vocabulary_token_fails_fast():
    blob = make_synthetic_tokenizer_blob()
    with pytest.raises(ValueError, match="outside the vocabulary"):
        screen_bytes_for_token_ids(blob, [TOKENIZER_TOKEN_COUNT])


def test_truncated_blob_fails_fast():
    blob = make_synthetic_tokenizer_blob()
    with pytest.raises(ValueError, match="ends before token"):
        read_tokenizer_entry_offsets(blob[:20])


@pytest.mark.skipif(not REAL_TOKENIZER_PATH.is_file(), reason="needs build/P3-T05.4.3/LLTOK.bin")
def test_real_tokenizer_blob_is_fully_consumed():
    blob = REAL_TOKENIZER_PATH.read_bytes()
    _, total_bytes = read_tokenizer_entry_offsets(blob)
    assert total_bytes == len(blob)

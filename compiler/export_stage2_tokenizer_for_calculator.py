"""P5-T02.1: export the Stage 2 tokenizer and 20 golden prompts as archived AppVars (host only).

Writes into build/P5-T02/:
  ECTKN.8xv  piece table. Header: uint16 LE vocabulary size, uint16 LE record bytes (27).
             One 27-byte record per token ID: uint8 piece length, 24 piece bytes (zero padded), int16 LE score.
  ECTKG.8xv  golden prompts. Header: uint16 LE prompt count (20), uint16 LE record bytes (194).
             One 194-byte record per prompt: uint8 text length, 64 text bytes (zero padded), uint8 token count,
             64 uint16 LE token IDs (zero padded).
Token IDs are the SentencePiece IDs (oracle: sentencepiece 0.2.3 encode). The exporter raises if the
integer reference (reference/stage2_bpe_integer_reference.py) disagrees with SentencePiece on any prompt.
golden/stage2_tokenizer/manifest.json records the prompts, token IDs, AppVar hashes and FNV-1a 32 of all IDs.
"""

import hashlib
import json
from pathlib import Path

import sentencepiece as spm

from reference.fnv1a_32 import fnv1a_32
from reference.stage2_bpe_integer_reference import (
    MAXIMUM_PIECE_BYTES,
    encode_text_into_token_ids_with_integer_bpe,
    load_vocabulary_entries_from_sentencepiece_model,
)
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_MODEL_PATH = REPOSITORY_ROOT / "datasets/tinystories_vocab1024/tinystories_bpe1024.model"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P5-T02"
MANIFEST_PATH = REPOSITORY_ROOT / "golden/stage2_tokenizer/manifest.json"
VOCABULARY_SIZE = 1024
PIECE_RECORD_BYTES = 27
GOLDEN_PROMPT_RECORD_BYTES = 194
MAXIMUM_PROMPT_BYTES = 64
MAXIMUM_TOKENS_PER_PROMPT = 64

GOLDEN_PROMPTS = [
    "Once upon a time, a cat sat.",
    "Lily went to the park with her mom.",
    "The dog was happy!",
    "Why is the sky blue?",
    "Tom found a red ball under the tree.",
    "Sam has 3 apples and 2 pears.",
    "One day, a little bird flew high.",
    "Ben and Mia played together all day.",
    "The end.",
    "A big tree fell down in the rain.",
    "Mommy made warm soup for dinner.",
    "They were very sad, but then they smiled.",
    "What is your favorite color?",
    "The little fish swam in the blue sea.",
    "Max likes to draw pictures of trees.",
    "Once there was a happy frog named Fred.",
    "He was not afraid of the dark.",
    "We can go outside and play now.",
    "Look at the big moon in the night sky!",
    "Ana's bag is under the bed.",
]


def build_piece_table_payload(vocabulary_entries) -> bytes:
    payload = bytearray(VOCABULARY_SIZE.to_bytes(2, "little") + PIECE_RECORD_BYTES.to_bytes(2, "little"))
    for entry in vocabulary_entries:
        piece = entry.piece_utf8_bytes
        record = bytearray(PIECE_RECORD_BYTES)
        record[0] = len(piece)
        record[1 : 1 + len(piece)] = piece
        record[1 + MAXIMUM_PIECE_BYTES : 1 + MAXIMUM_PIECE_BYTES + 2] = entry.integer_score.to_bytes(
            2, "little", signed=True
        )
        payload += record
    return bytes(payload)


def build_golden_prompt_payload(prompt_token_ids_by_text: list[tuple[str, list[int]]]) -> bytes:
    payload = bytearray(len(prompt_token_ids_by_text).to_bytes(2, "little"))
    payload += GOLDEN_PROMPT_RECORD_BYTES.to_bytes(2, "little")
    for prompt_text, token_ids in prompt_token_ids_by_text:
        prompt_bytes = prompt_text.encode("ascii")
        record = bytearray(GOLDEN_PROMPT_RECORD_BYTES)
        record[0] = len(prompt_bytes)
        record[1 : 1 + len(prompt_bytes)] = prompt_bytes
        record[1 + MAXIMUM_PROMPT_BYTES] = len(token_ids)
        for index, token_id in enumerate(token_ids):
            start = 2 + MAXIMUM_PROMPT_BYTES + 2 * index
            record[start : start + 2] = token_id.to_bytes(2, "little")
        payload += record
    return bytes(payload)


def sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    if any(len(prompt.encode("ascii")) > MAXIMUM_PROMPT_BYTES for prompt in GOLDEN_PROMPTS):
        raise ValueError("a golden prompt is longer than 64 bytes")
    processor = spm.SentencePieceProcessor(model_file=str(TOKENIZER_MODEL_PATH))
    vocabulary_entries = load_vocabulary_entries_from_sentencepiece_model(TOKENIZER_MODEL_PATH)

    prompt_token_ids_by_text = []
    for prompt_text in GOLDEN_PROMPTS:
        oracle_token_ids = processor.encode(prompt_text, out_type=int)
        reference_token_ids = encode_text_into_token_ids_with_integer_bpe(prompt_text, vocabulary_entries)
        if reference_token_ids != oracle_token_ids:
            raise ValueError(f"integer reference differs from SentencePiece on {prompt_text!r}")
        if len(oracle_token_ids) > MAXIMUM_TOKENS_PER_PROMPT:
            raise ValueError(f"{prompt_text!r} encodes to {len(oracle_token_ids)} tokens, above 64")
        if 0 in oracle_token_ids:
            raise ValueError(f"{prompt_text!r} contains an unknown token; golden prompts must be fully covered")
        prompt_token_ids_by_text.append((prompt_text, oracle_token_ids))

    piece_table_payload = build_piece_table_payload(vocabulary_entries)
    golden_prompt_payload = build_golden_prompt_payload(prompt_token_ids_by_text)
    APPVAR_DIRECTORY.mkdir(parents=True, exist_ok=True)
    convert_raw_bytes_to_archived_appvar(piece_table_payload, "ECTKN", APPVAR_DIRECTORY)
    convert_raw_bytes_to_archived_appvar(golden_prompt_payload, "ECTKG", APPVAR_DIRECTORY)

    all_token_ids_as_uint16_le = b"".join(
        token_id.to_bytes(2, "little") for _, token_ids in prompt_token_ids_by_text for token_id in token_ids
    )
    manifest = {
        "format_version": 1,
        "tokenizer_model_sha256": sha256_hex(TOKENIZER_MODEL_PATH.read_bytes()),
        "appvar_sha256": {
            "ECTKN": sha256_hex(piece_table_payload),
            "ECTKG": sha256_hex(golden_prompt_payload),
        },
        "token_ids_fnv1a32_all_prompts_uint16_le": fnv1a_32(all_token_ids_as_uint16_le),
        "prompts": [
            {"text": prompt_text, "token_ids": token_ids} for prompt_text, token_ids in prompt_token_ids_by_text
        ],
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()

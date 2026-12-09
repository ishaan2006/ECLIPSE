"""S3-T07: export the Stage 3 tok_v1 tokenizer and 20 golden prompts (including special tokens) as archived AppVars.

Writes into build/S3-T07/:
  S3TKN.8xv  piece table. Header: uint16 LE vocabulary size (1024), uint16 LE record bytes (27).
             One 27-byte record per token ID: uint8 piece length, 24 piece bytes (zero padded), int16 LE score.
  S3TKG.8xv  golden prompts. Header: uint16 LE prompt count (20), uint16 LE record bytes (194).
             One 194-byte record per prompt: uint8 text length, 64 text bytes (zero padded), uint8 token count,
             64 uint16 LE token IDs (zero padded).
Also verifies that reference/stage2_bpe_integer_reference.py (with special_tokens=STAGE3_SPECIAL_TOKENS)
agrees with SentencePiece on all 20 golden prompts for both encoding and decoding.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import sentencepiece as spm

from compiler.export_stage2_tokenizer_for_calculator import (
    MAXIMUM_PROMPT_BYTES,
    MAXIMUM_TOKENS_PER_PROMPT,
    build_golden_prompt_payload,
    build_piece_table_payload,
)
from reference.fnv1a_32 import fnv1a_32
from reference.stage2_bpe_integer_reference import (
    STAGE3_SPECIAL_TOKENS,
    decode_token_ids_with_integer_bpe,
    encode_text_into_token_ids_with_integer_bpe,
    load_vocabulary_entries_from_sentencepiece_model,
)
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_MODEL_PATH = REPOSITORY_ROOT / "datasets/stage3_tok_v1/tok_v1.model"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/S3-T07"
MANIFEST_PATH = REPOSITORY_ROOT / "golden/stage3_tokenizer/manifest.json"

STAGE3_GOLDEN_PROMPTS = [
    "<ste><user>what is a lid<bot>A lid covers a container.<end>",
    "<ste><user>3*12<bot><calc>3*12</calc>36<end>",
    "<normal><user>hi<bot>Hello. Ask a question.<end>",
    "<ste><user>8/0<bot><calc>8/0</calc>ERR<end>",
    "<ste><user>-17/5<bot><calc>-17/5</calc>-3<end>",
    "<ste><user>my name is sam<bot>Your name is Sam.<end>",
    "<ste><user>talk normally<normal><bot>Okay.<end>",
    "<normal><user>use ste<ste><bot>I will use STE.<end>",
    "<ste><user>why does ice melt<bot>Heat melts solid ice.<end>",
    "<ste><user>remember 42<bot>Your number is 42.<end>",
    "Once upon a time, a small bird found a seed.",
    "The cat climbed into the warm box and slept.",
    "<ste><user>what is 2+3*4<bot><calc>2+3*4</calc>14<end>",
    "<ste><user>are whales fish<bot>Whales are mammals.<end>",
    "<normal><user>what can you do<bot>I solve math and explain.<end>",
    "<ste><user>how to wash hands<bot>Use water and soap.<end>",
    "<ste><user>100-37<bot><calc>100-37</calc>63<end>",
    "<ste><user>who won tonight<bot>I have no internet.<end>",
    "<ste><user>shorter<bot>Use short sentences.<end>",
    "<ste><user>what do roots do<bot>Roots absorb water.<end>",
]


def _sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def export_stage3_tokenizer(
    model_path: Path = TOKENIZER_MODEL_PATH,
    appvar_dir: Path = APPVAR_DIRECTORY,
    manifest_path: Path = MANIFEST_PATH,
) -> dict:
    if any(len(prompt.encode("ascii")) > MAXIMUM_PROMPT_BYTES for prompt in STAGE3_GOLDEN_PROMPTS):
        raise ValueError("a golden prompt exceeds 64 ASCII bytes")
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    vocabulary_entries = load_vocabulary_entries_from_sentencepiece_model(model_path)

    prompt_token_ids_by_text: list[tuple[str, list[int]]] = []
    decoded_bytes_concat = bytearray()
    for prompt_text in STAGE3_GOLDEN_PROMPTS:
        oracle_token_ids = processor.encode(prompt_text, out_type=int)
        reference_token_ids = encode_text_into_token_ids_with_integer_bpe(
            prompt_text, vocabulary_entries, special_tokens=STAGE3_SPECIAL_TOKENS
        )
        if reference_token_ids != oracle_token_ids:
            raise ValueError(f"integer BPE reference differs from SentencePiece on {prompt_text!r}")
        decoded_text = decode_token_ids_with_integer_bpe(reference_token_ids, vocabulary_entries)
        if decoded_text != prompt_text:
            raise ValueError(f"integer BPE decode round-trip mismatch on {prompt_text!r}: got {decoded_text!r}")
        if len(oracle_token_ids) > MAXIMUM_TOKENS_PER_PROMPT:
            raise ValueError(f"{prompt_text!r} encodes to {len(oracle_token_ids)} tokens, above 64")
        if 0 in oracle_token_ids:
            raise ValueError(f"{prompt_text!r} contains <unk>")
        prompt_token_ids_by_text.append((prompt_text, oracle_token_ids))
        decoded_bytes_concat.extend(decoded_text.encode("ascii"))

    piece_table_payload = build_piece_table_payload(vocabulary_entries)
    golden_prompt_payload = build_golden_prompt_payload(prompt_token_ids_by_text)
    appvar_dir.mkdir(parents=True, exist_ok=True)
    convert_raw_bytes_to_archived_appvar(piece_table_payload, "S3TKN", appvar_dir)
    convert_raw_bytes_to_archived_appvar(golden_prompt_payload, "S3TKG", appvar_dir)

    all_token_ids_as_uint16_le = b"".join(
        token_id.to_bytes(2, "little") for _, token_ids in prompt_token_ids_by_text for token_id in token_ids
    )
    manifest = {
        "format_version": 1,
        "tokenizer_version": "tok_v1",
        "tokenizer_model_sha256": _sha256_hex(model_path.read_bytes()),
        "appvar_sha256": {
            "S3TKN": _sha256_hex(piece_table_payload),
            "S3TKG": _sha256_hex(golden_prompt_payload),
        },
        "token_ids_fnv1a32_all_prompts_uint16_le": fnv1a_32(all_token_ids_as_uint16_le),
        "decoded_text_fnv1a32_all_prompts_ascii": fnv1a_32(bytes(decoded_bytes_concat)),
        "prompts": [
            {"text": prompt_text, "token_ids": token_ids} for prompt_text, token_ids in prompt_token_ids_by_text
        ],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    export_stage3_tokenizer()


if __name__ == "__main__":
    main()

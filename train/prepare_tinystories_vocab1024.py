"""P4-T04: Stage 2 data and tokenizer for TinyStories (host only).

Input: datasets/tinystories_raw/TinyStoriesV2-GPT4-{train,valid}.txt (stories separated by a line "<|endoftext|>").
Outputs in datasets/tinystories_vocab1024/ (gitignored):
  tinystories_bpe1024.model       SentencePiece BPE, vocabulary 1024, identity normalization, unk 0, bos 1, eos 2
  train_tokens_uint16.bin         all training stories, each as BOS + tokens + EOS, little-endian uint16
  valid_tokens_uint16.bin         the same for the validation stories
  manifest.json                   SHA-256 of each file, story and token counts, unknown-token rate on validation

Identity normalization keeps the round trip exact: decode(encode(text)) equals the text with whitespace runs
collapsed and newlines turned into spaces (checked in tests/test_tinystories_tokenizer.py).
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RAW_DIRECTORY = REPOSITORY_ROOT / "datasets/tinystories_raw"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "datasets/tinystories_vocab1024"
TRAIN_TEXT_PATH = RAW_DIRECTORY / "TinyStoriesV2-GPT4-train.txt"
VALID_TEXT_PATH = RAW_DIRECTORY / "TinyStoriesV2-GPT4-valid.txt"
TOKENIZER_MODEL_PREFIX = OUTPUT_DIRECTORY / "tinystories_bpe1024"
BPE_TRAINING_TEXT_PATH = OUTPUT_DIRECTORY / "bpe_training_text.txt"
VOCABULARY_SIZE = 1024
UNKNOWN_TOKEN_ID = 0
BEGINNING_OF_STORY_TOKEN_ID = 1
END_OF_STORY_TOKEN_ID = 2
BPE_TRAINING_TEXT_BYTES = 30_000_000
STORY_SEPARATOR = "<|endoftext|>"
STORIES_PER_ENCODE_BATCH = 20_000


def read_stories(text_path: Path):
    """Yields each story as one string with internal newlines replaced by spaces. Empty stories are skipped."""
    with text_path.open(encoding="utf-8") as text_file:
        story_lines = []
        for line in text_file:
            if line.strip() == STORY_SEPARATOR:
                story_text = " ".join(" ".join(story_lines).split())
                story_lines = []
                if story_text:
                    yield story_text
            else:
                story_lines.append(line)
        final_story_text = " ".join(" ".join(story_lines).split())
        if final_story_text:
            yield final_story_text


def write_bpe_training_text(train_text_path: Path, training_text_path: Path) -> int:
    """Writes the first BPE_TRAINING_TEXT_BYTES of stories, one story per line. Returns the number of stories written."""
    written_bytes = 0
    story_count = 0
    with training_text_path.open("w", encoding="utf-8") as training_file:
        for story_text in read_stories(train_text_path):
            training_file.write(story_text + "\n")
            written_bytes += len(story_text.encode("utf-8")) + 1
            story_count += 1
            if written_bytes >= BPE_TRAINING_TEXT_BYTES:
                break
    return story_count


def train_tokenizer(training_text_path: Path) -> None:
    spm.SentencePieceTrainer.train(
        input=str(training_text_path),
        model_prefix=str(TOKENIZER_MODEL_PREFIX),
        model_type="bpe",
        vocab_size=VOCABULARY_SIZE,
        character_coverage=1.0,
        normalization_rule_name="identity",
        byte_fallback=False,
        unk_id=UNKNOWN_TOKEN_ID,
        bos_id=BEGINNING_OF_STORY_TOKEN_ID,
        eos_id=END_OF_STORY_TOKEN_ID,
        pad_id=-1,
        input_sentence_size=200_000,
        shuffle_input_sentence=True,
        seed_sentencepiece_size=1_000_000,
        minloglevel=2,
    )


def encode_split_to_uint16_file(text_path: Path, output_path: Path, tokenizer: spm.SentencePieceProcessor) -> dict:
    story_count = 0
    token_count = 0
    unknown_token_count = 0
    with output_path.open("wb") as output_file:
        batch = []
        def flush_batch():
            nonlocal token_count, unknown_token_count
            if not batch:
                return
            encoded_stories = tokenizer.encode(batch, out_type=int, num_threads=4)
            for token_ids in encoded_stories:
                story_token_ids = [BEGINNING_OF_STORY_TOKEN_ID, *token_ids, END_OF_STORY_TOKEN_ID]
                story_array = np.asarray(story_token_ids, dtype="<u2")
                output_file.write(story_array.tobytes())
                token_count += len(story_array)
                unknown_token_count += int(np.sum(story_array == UNKNOWN_TOKEN_ID))
            batch.clear()
        for story_text in read_stories(text_path):
            batch.append(story_text)
            story_count += 1
            if len(batch) >= STORIES_PER_ENCODE_BATCH:
                flush_batch()
        flush_batch()
    return {
        "story_count": story_count,
        "token_count": token_count,
        "unknown_token_count": unknown_token_count,
        "unknown_token_rate": unknown_token_count / token_count,
    }


def sha256_of_file(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    for required_path in (TRAIN_TEXT_PATH, VALID_TEXT_PATH):
        if not required_path.is_file():
            raise FileNotFoundError(f"missing TinyStories file {required_path}; download it first (see docs)")
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    training_story_count = write_bpe_training_text(TRAIN_TEXT_PATH, BPE_TRAINING_TEXT_PATH)
    train_tokenizer(BPE_TRAINING_TEXT_PATH)
    tokenizer = spm.SentencePieceProcessor(model_file=str(TOKENIZER_MODEL_PREFIX.with_suffix(".model")))
    if tokenizer.get_piece_size() != VOCABULARY_SIZE:
        raise ValueError(f"tokenizer has {tokenizer.get_piece_size()} pieces, expected {VOCABULARY_SIZE}")

    train_statistics = encode_split_to_uint16_file(TRAIN_TEXT_PATH, OUTPUT_DIRECTORY / "train_tokens_uint16.bin", tokenizer)
    valid_statistics = encode_split_to_uint16_file(VALID_TEXT_PATH, OUTPUT_DIRECTORY / "valid_tokens_uint16.bin", tokenizer)
    manifest = {
        "format_version": 1,
        "dataset": "roneneldan/TinyStories TinyStoriesV2-GPT4 (license cdla-sharing-1.0)",
        "vocabulary_size": VOCABULARY_SIZE,
        "bpe_training_story_count": training_story_count,
        "tokenizer_model_sha256": sha256_of_file(TOKENIZER_MODEL_PREFIX.with_suffix(".model")),
        "train": {**train_statistics, "tokens_sha256": sha256_of_file(OUTPUT_DIRECTORY / "train_tokens_uint16.bin")},
        "valid": {**valid_statistics, "tokens_sha256": sha256_of_file(OUTPUT_DIRECTORY / "valid_tokens_uint16.bin")},
    }
    (OUTPUT_DIRECTORY / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), file=sys.stdout)
    BPE_TRAINING_TEXT_PATH.unlink()


if __name__ == "__main__":
    main()

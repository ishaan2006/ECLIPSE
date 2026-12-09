"""S3-T07: Train and freeze the 1,024-token Stage 3 BPE tokenizer (tok_v1) on SimpleStories plus chat data.

Total vocabulary size: 1,024 tokens (3 control tokens: <unk>=0, <s>=1, </s>=2; 7 Stage 3 special tokens:
<user>=3, <bot>=4, <end>=5, <calc>=6, </calc>=7, <ste>=8, <normal>=9; plus 1,014 learned BPE pieces/merges).
Also re-filters bot replies in the frozen chat corpus at the 45-token cap and writes uint16 token streams for
SimpleStories training and validation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm

from reference.stage2_bpe_integer_reference import (
    STAGE3_SPECIAL_TOKENS,
    encode_text_into_token_ids_with_integer_bpe,
    load_vocabulary_entries_from_sentencepiece_model,
)
from train.stage3_chat_filters import serialize_chatml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SIMPLESTORIES_DIRECTORY = REPOSITORY_ROOT / "datasets/simplestories"
CHAT_DIRECTORY = REPOSITORY_ROOT / "datasets/stage3_chat"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "datasets/stage3_tok_v1"
TOKENIZER_MODEL_PREFIX = OUTPUT_DIRECTORY / "tok_v1"
VOCABULARY_SIZE = 1024
UNKNOWN_TOKEN_ID = 0
BEGINNING_OF_STORY_TOKEN_ID = 1
END_OF_STORY_TOKEN_ID = 2
BPE_TRAINING_STORY_BYTES = 15_000_000
MAX_TRAIN_STORIES_TO_ENCODE = 250_000
STORIES_PER_ENCODE_BATCH = 20_000
BOT_REPLY_MAX_TOKENS = 45


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=True) + "\n" for record in records),
        encoding="utf-8",
    )


def _sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_bpe_training_corpus(
    stories_train_path: Path,
    chat_records: list[dict[str, Any]],
    output_path: Path,
    max_story_bytes: int = BPE_TRAINING_STORY_BYTES,
) -> dict[str, int]:
    written_story_bytes = 0
    story_lines = 0
    chat_lines = 0
    all_printable_ascii = "".join(chr(code) for code in range(0x20, 0x7F))
    with output_path.open("w", encoding="utf-8") as out:
        out.write(all_printable_ascii + "\n")
        for record in chat_records:
            chatml = serialize_chatml(record).replace("\n", " ")
            for _ in range(20):
                out.write(chatml + "\n")
                chat_lines += 1
        with stories_train_path.open(encoding="utf-8") as stories_in:
            for line in stories_in:
                text = line.strip()
                if not text:
                    continue
                out.write(text + "\n")
                written_story_bytes += len(text.encode("utf-8")) + 1
                story_lines += 1
                if written_story_bytes >= max_story_bytes:
                    break
    return {
        "bpe_story_lines": story_lines,
        "bpe_story_bytes": written_story_bytes,
        "bpe_chat_lines": chat_lines,
    }


def train_tok_v1_sentencepiece(training_text_path: Path, model_prefix: Path) -> Path:
    spm.SentencePieceTrainer.train(
        input=str(training_text_path),
        model_prefix=str(model_prefix),
        model_type="bpe",
        vocab_size=VOCABULARY_SIZE,
        character_coverage=1.0,
        normalization_rule_name="identity",
        byte_fallback=False,
        unk_id=UNKNOWN_TOKEN_ID,
        bos_id=BEGINNING_OF_STORY_TOKEN_ID,
        eos_id=END_OF_STORY_TOKEN_ID,
        pad_id=-1,
        user_defined_symbols=list(STAGE3_SPECIAL_TOKENS),
        input_sentence_size=150_000,
        shuffle_input_sentence=True,
        seed_sentencepiece_size=500_000,
        minloglevel=2,
    )
    return model_prefix.with_suffix(".model")


def refilter_conversations_by_token_cap(
    records: list[dict[str, Any]],
    processor: spm.SentencePieceProcessor,
    max_reply_tokens: int = BOT_REPLY_MAX_TOKENS,
) -> tuple[list[dict[str, Any]], int, int]:
    kept: list[dict[str, Any]] = []
    dropped = 0
    max_observed_tokens = 0
    for record in records:
        exceeds = False
        for turn in record["turns"]:
            if turn["role"] == "bot":
                token_ids = processor.encode(turn["text"].replace("\n", " "), out_type=int)
                max_observed_tokens = max(max_observed_tokens, len(token_ids))
                if len(token_ids) > max_reply_tokens:
                    exceeds = True
                    break
        if exceeds:
            dropped += 1
        else:
            kept.append(record)
    return kept, dropped, max_observed_tokens


def encode_stories_to_uint16(
    text_path: Path,
    output_path: Path,
    processor: spm.SentencePieceProcessor,
    max_stories: int | None = None,
) -> dict[str, int | float]:
    story_count = 0
    token_count = 0
    unknown_count = 0
    with output_path.open("wb") as output_file, text_path.open(encoding="utf-8") as input_file:
        batch: list[str] = []

        def flush_batch() -> None:
            nonlocal token_count, unknown_count
            if not batch:
                return
            encoded_batch = processor.encode(batch, out_type=int, num_threads=4)
            for ids in encoded_batch:
                row = np.asarray([BEGINNING_OF_STORY_TOKEN_ID, *ids, END_OF_STORY_TOKEN_ID], dtype="<u2")
                output_file.write(row.tobytes())
                token_count += int(row.size)
                unknown_count += int(np.sum(row == UNKNOWN_TOKEN_ID))
            batch.clear()

        for line in input_file:
            text = line.strip()
            if not text:
                continue
            batch.append(text)
            story_count += 1
            if len(batch) >= STORIES_PER_ENCODE_BATCH:
                flush_batch()
            if max_stories is not None and story_count >= max_stories:
                break
        flush_batch()
    return {
        "story_count": story_count,
        "token_count": token_count,
        "unknown_token_count": unknown_count,
        "unknown_token_rate": unknown_count / max(1, token_count),
    }


def prepare_stage3_tokenizer(
    simplestories_dir: Path = SIMPLESTORIES_DIRECTORY,
    chat_dir: Path = CHAT_DIRECTORY,
    output_dir: Path = OUTPUT_DIRECTORY,
    max_story_bytes: int = BPE_TRAINING_STORY_BYTES,
    max_train_stories: int | None = MAX_TRAIN_STORIES_TO_ENCODE,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_chat = _load_jsonl(chat_dir / "train/chat_train.jsonl")
    eval_general = _load_jsonl(chat_dir / "eval/general.jsonl")
    eval_recall = _load_jsonl(chat_dir / "eval/name_recall.jsonl")
    eval_calc = _load_jsonl(chat_dir / "eval/calc.jsonl")

    training_text_path = output_dir / "bpe_training_corpus.txt"
    corpus_stats = write_bpe_training_corpus(
        simplestories_dir / "stories_train.txt",
        train_chat,
        training_text_path,
        max_story_bytes=max_story_bytes,
    )
    model_path = train_tok_v1_sentencepiece(training_text_path, output_dir / "tok_v1")
    training_text_path.unlink(missing_ok=True)

    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    if processor.get_piece_size() != VOCABULARY_SIZE:
        raise ValueError(f"expected {VOCABULARY_SIZE} tokens, got {processor.get_piece_size()}")
    for index, special in enumerate(STAGE3_SPECIAL_TOKENS, start=3):
        if processor.id_to_piece(index) != special:
            raise ValueError(f"special token {special} at {index} does not match {processor.id_to_piece(index)}")

    vocabulary_entries = load_vocabulary_entries_from_sentencepiece_model(model_path)
    probe_text = "<ste><user>what is 3*4<bot><calc>3*4</calc>12<end>"
    if encode_text_into_token_ids_with_integer_bpe(
        probe_text, vocabulary_entries, special_tokens=STAGE3_SPECIAL_TOKENS
    ) != processor.encode(probe_text, out_type=int):
        raise ValueError("integer BPE reference disagrees with SentencePiece on special-token probe")

    train_chat_kept, train_chat_dropped, max_train_reply_tokens = refilter_conversations_by_token_cap(
        train_chat, processor
    )
    eval_general_kept, eval_general_dropped, _ = refilter_conversations_by_token_cap(eval_general, processor)
    eval_recall_kept, eval_recall_dropped, _ = refilter_conversations_by_token_cap(eval_recall, processor)
    eval_calc_kept, eval_calc_dropped, _ = refilter_conversations_by_token_cap(eval_calc, processor)
    eval_all_kept = eval_general_kept + eval_recall_kept + eval_calc_kept

    _write_jsonl(chat_dir / "train/chat_train_45tok.jsonl", train_chat_kept)
    _write_jsonl(chat_dir / "eval/general_45tok.jsonl", eval_general_kept)
    _write_jsonl(chat_dir / "eval/name_recall_45tok.jsonl", eval_recall_kept)
    _write_jsonl(chat_dir / "eval/calc_45tok.jsonl", eval_calc_kept)
    _write_jsonl(chat_dir / "eval/all_eval_45tok.jsonl", eval_all_kept)

    train_story_stats = encode_stories_to_uint16(
        simplestories_dir / "stories_train.txt",
        output_dir / "train_tokens_uint16.bin",
        processor,
        max_stories=max_train_stories,
    )
    valid_story_stats = encode_stories_to_uint16(
        simplestories_dir / "stories_validation.txt",
        output_dir / "valid_tokens_uint16.bin",
        processor,
        max_stories=None,
    )

    chat_train_tokens = [
        len(processor.encode(serialize_chatml(record).replace("\n", " "), out_type=int))
        for record in train_chat_kept
    ]
    manifest = {
        "version": "tok_v1",
        "vocabulary_size": VOCABULARY_SIZE,
        "special_tokens": {token: index for index, token in enumerate(STAGE3_SPECIAL_TOKENS, start=3)},
        "model_sha256": _sha256_of_file(model_path),
        **corpus_stats,
        "chat_refilter_45_tokens": {
            "train_kept": len(train_chat_kept),
            "train_dropped": train_chat_dropped,
            "max_train_reply_tokens_before_filter": max_train_reply_tokens,
            "eval_general_kept": len(eval_general_kept),
            "eval_general_dropped": eval_general_dropped,
            "eval_recall_kept": len(eval_recall_kept),
            "eval_recall_dropped": eval_recall_dropped,
            "eval_calc_kept": len(eval_calc_kept),
            "eval_calc_dropped": eval_calc_dropped,
            "eval_total_kept": len(eval_all_kept),
            "chat_train_total_tokens": int(sum(chat_train_tokens)),
            "chat_train_mean_tokens_per_conversation": round(
                sum(chat_train_tokens) / max(1, len(chat_train_tokens)), 2
            ),
        },
        "stories_train": {
            **train_story_stats,
            "tokens_sha256": _sha256_of_file(output_dir / "train_tokens_uint16.bin"),
        },
        "stories_validation": {
            **valid_story_stats,
            "tokens_sha256": _sha256_of_file(output_dir / "valid_tokens_uint16.bin"),
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    print(json.dumps(prepare_stage3_tokenizer(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Download and normalize SimpleStories, with a deterministic 1% validation split."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, TextIO

DATASET_ID = "SimpleStories/SimpleStories"
SEED = 20261112
REPLACEMENTS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
    }
)


def normalize_story_to_ascii(story: str) -> str:
    """Normalize common punctuation and remove characters outside printable ASCII/newline."""
    if not isinstance(story, str):
        raise TypeError(f"story must be str, got {type(story).__name__}")
    normalized = unicodedata.normalize("NFKC", story).translate(REPLACEMENTS)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    output = []
    for character in normalized:
        codepoint = ord(character)
        if character == "\n" or 0x20 <= codepoint <= 0x7E:
            output.append(character)
        elif codepoint > 0x7F:
            continue
        else:
            output.append(" ")
    return " ".join("".join(output).split())


def is_validation_record(seed: int, row_index: int, story: str) -> bool:
    digest = hashlib.sha256(f"{seed}\0{row_index}\0{story}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % 100 == 0


def _write_jsonl_record(output: TextIO, record: dict[str, Any]) -> None:
    output.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")


def prepare_dataset(output_directory: Path, seed: int = SEED) -> dict[str, int | str]:
    """Stream the HF train split into line-aligned text files and a label sidecar."""
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError("Install the 'datasets' package in .venv before running") from error

    output_directory.mkdir(parents=True, exist_ok=True)
    temporary_paths: list[Path] = []
    handles: list[TextIO] = []
    final_paths = [
        output_directory / "stories_train.txt",
        output_directory / "stories_validation.txt",
        output_directory / "labels.jsonl",
    ]
    try:
        for final_path in final_paths:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{final_path.name}.", suffix=".partial", dir=output_directory
            )
            temporary_paths.append(Path(temporary_name))
            handles.append(os.fdopen(descriptor, "w", encoding="utf-8", newline="\n"))
        train_output, validation_output, labels_output = handles

        dataset = load_dataset(DATASET_ID, split="train", streaming=True)
        story_count = 0
        empty_story_count = 0
        train_story_count = 0
        validation_story_count = 0
        train_character_count = 0
        validation_character_count = 0
        for row_index, row in enumerate(dataset):
            story = normalize_story_to_ascii(row.get("story", ""))
            if not story:
                empty_story_count += 1
                continue
            validation = is_validation_record(seed, row_index, story)
            split_name = "validation" if validation else "train"
            destination = validation_output if validation else train_output
            destination.write(story + "\n")
            if validation:
                validation_story_count += 1
                validation_character_count += len(story)
            else:
                train_story_count += 1
                train_character_count += len(story)
            _write_jsonl_record(
                labels_output,
                {
                    "row_index": row_index,
                    "split": split_name,
                    "topic": row.get("topic", ""),
                    "theme": row.get("theme", ""),
                    "style": row.get("style", ""),
                },
            )
            story_count += 1

        for handle in handles:
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        handles.clear()
        for temporary_path, final_path in zip(temporary_paths, final_paths, strict=True):
            os.replace(temporary_path, final_path)

        stats: dict[str, int | str] = {
            "dataset_id": DATASET_ID,
            "seed": seed,
            "source_split": "train",
            "story_count": story_count,
            "empty_story_count": empty_story_count,
            "train_story_count": train_story_count,
            "validation_story_count": validation_story_count,
            "train_character_count": train_character_count,
            "validation_character_count": validation_character_count,
        }
        (output_directory / "stats.json").write_text(
            json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return stats
    finally:
        for handle in handles:
            handle.close()
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("datasets/simplestories"),
    )
    parser.add_argument("--seed", type=int, default=SEED)
    arguments = parser.parse_args()
    print(json.dumps(prepare_dataset(arguments.output_directory, arguments.seed), indent=2))


if __name__ == "__main__":
    main()

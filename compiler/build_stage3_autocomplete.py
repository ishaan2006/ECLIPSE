"""S3-T13: build and export Stage 3 dictionary autocomplete (`S3ACO.8xv`) and 100 golden prefix vectors (`S3ACG.8xv`).

Extracts 2,500 lowercased ASCII words ranked by frequency from the frozen Stage 3 chat training set
(`datasets/stage3_chat/train/chat_train_45tok.jsonl`) supplemented by SimpleStories
(`datasets/simplestories/stories_train.jsonl`), builds the 5-slot next-word table, and exports:
  - `build/S3-T13/S3ACO.8xv`: dictionary + next-word AppVar (65,008 payload bytes, fits 1 sector).
  - `build/S3-T13/S3ACG.8xv`: 100 test cases (prefix + previous word + expected 5 uint16 suggestion indices).
  - `golden/stage3_autocomplete/manifest.json`: human-readable manifest with SHA-256 and FNV-1a-32 hashes.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

from reference.fnv1a_32 import fnv1a_32
from reference.stage3_autocomplete_reference import (
    MAX_WORD_BYTES,
    SUGGESTION_SLOTS,
    VOCABULARY_WORD_COUNT,
    AutocompleteTable,
    build_autocomplete_table_from_texts,
    pack_autocomplete_table_bytes,
)
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CHAT_TRAIN_PATH = REPOSITORY_ROOT / "datasets/stage3_chat/train/chat_train_45tok.jsonl"
TOOL_TRAIN_PATH = REPOSITORY_ROOT / "datasets/stage3_tool_train/train_v1.jsonl"
STORIES_TRAIN_PATH = REPOSITORY_ROOT / "datasets/simplestories/stories_train.txt"

MATH_CURATED_PHRASES: tuple[str, ...] = (
    "what is", "how many", "find the", "solve for", "calculate the", "evaluate the",
    "simplify", "factor", "expand", "solve", "calculate", "compute", "evaluate",
    "plus", "minus", "times", "divided by", "equals", "percent of", "percentage",
    "square root", "cube root", "sqrt", "power", "exponent", "squared", "cubed",
    "fraction", "decimal", "ratio", "proportion", "remainder", "modulo", "mod",
    "sum of", "product of", "difference", "quotient", "average", "mean", "median",
    "mode", "range", "variance", "standard deviation", "probability", "factorial",
    "permutation", "combination", "prime", "gcd", "lcm", "absolute value", "abs",
    "equation", "inequality", "system", "quadratic", "polynomial", "linear",
    "slope", "intercept", "vertex", "parabola", "function", "domain", "range",
    "derivative of", "integral of", "limit of", "series", "matrix", "determinant",
    "inverse", "transpose", "vector", "dot product", "cross product", "eigenvalue",
    "sin", "cos", "tan", "arcsin", "arccos", "arctan", "radian", "degree", "angle",
    "triangle", "hypotenuse", "pythagorean", "circle", "radius", "diameter",
    "circumference", "area of", "volume of", "perimeter of", "surface area",
    "rectangle", "square", "sphere", "cylinder", "cone", "prism", "pyramid",
    "log", "ln", "logarithm", "exponential", "convert", "feet to inches",
    "inches to feet", "meters to feet", "miles to kilometers", "celsius to fahrenheit",
    "fahrenheit to celsius", "hours to minutes", "minutes to seconds", "grams",
    "kilograms", "pounds", "ounces", "liters", "gallons", "graph", "plot", "table",
)
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/S3-T13"
MANIFEST_PATH = REPOSITORY_ROOT / "golden/stage3_autocomplete/manifest.json"
GOLDEN_CASE_COUNT = 100
GOLDEN_RECORD_BYTES = 42  # uint8 prefix_len, 15 prefix_bytes, uint8 prev_len, 15 prev_bytes, 5 x uint16 expected
GOLDEN_HEADER_BYTES = 4  # uint16 case_count, uint16 record_bytes

# 100 deterministic test cases (85 prefix queries + 15 next-word queries with empty prefix)
TEST_QUERIES: tuple[tuple[str, str], ...] = (
    ("w", ""),
    ("wh", ""),
    ("wha", ""),
    ("what", ""),
    ("h", ""),
    ("ho", ""),
    ("how", ""),
    ("he", ""),
    ("hel", ""),
    ("t", ""),
    ("th", ""),
    ("the", ""),
    ("ta", ""),
    ("tal", ""),
    ("talk", ""),
    ("u", ""),
    ("us", ""),
    ("use", ""),
    ("s", ""),
    ("st", ""),
    ("sh", ""),
    ("sho", ""),
    ("shor", ""),
    ("m", ""),
    ("my", ""),
    ("ma", ""),
    ("mat", ""),
    ("mo", ""),
    ("mor", ""),
    ("more", ""),
    ("n", ""),
    ("na", ""),
    ("nam", ""),
    ("name", ""),
    ("no", ""),
    ("nor", ""),
    ("norm", ""),
    ("a", ""),
    ("an", ""),
    ("ar", ""),
    ("are", ""),
    ("b", ""),
    ("bo", ""),
    ("bi", ""),
    ("bir", ""),
    ("c", ""),
    ("ca", ""),
    ("cal", ""),
    ("can", ""),
    ("co", ""),
    ("con", ""),
    ("d", ""),
    ("do", ""),
    ("de", ""),
    ("det", ""),
    ("deta", ""),
    ("e", ""),
    ("ex", ""),
    ("exp", ""),
    ("f", ""),
    ("fi", ""),
    ("fo", ""),
    ("fr", ""),
    ("g", ""),
    ("gi", ""),
    ("go", ""),
    ("gr", ""),
    ("i", ""),
    ("in", ""),
    ("is", ""),
    ("ic", ""),
    ("j", ""),
    ("ju", ""),
    ("k", ""),
    ("kn", ""),
    ("l", ""),
    ("li", ""),
    ("lo", ""),
    ("o", ""),
    ("on", ""),
    ("p", ""),
    ("pl", ""),
    ("r", ""),
    ("re", ""),
    ("z", ""),
    # 15 next-word queries (empty prefix, non-empty previous word)
    ("", "what"),
    ("", "how"),
    ("", "my"),
    ("", "name"),
    ("", "is"),
    ("", "talk"),
    ("", "use"),
    ("", "more"),
    ("", "the"),
    ("", "a"),
    ("", "in"),
    ("", "to"),
    ("", "can"),
    ("", "do"),
    ("", ""),
)


def _sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def load_corpus_texts_for_autocomplete(
    chat_path: Path = CHAT_TRAIN_PATH,
    tool_path: Path = TOOL_TRAIN_PATH,
    stories_path: Path = STORIES_TRAIN_PATH,
    max_stories: int = 2000,
) -> tuple[list[str], list[str]]:
    chat_texts: list[str] = list(MATH_CURATED_PHRASES) * 100
    if chat_path.is_file():
        with chat_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                for turn in row.get("turns", []):
                    if turn.get("role") == "user":
                        chat_texts.append(str(turn.get("text", "")))
    if tool_path.is_file():
        with tool_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                for turn in row.get("turns", []):
                    if turn.get("role") == "user":
                        chat_texts.append(str(turn.get("text", "")))

    story_texts: list[str] = []
    if stories_path.is_file():
        with stories_path.open("r", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                if idx >= max_stories:
                    break
                text = line.strip()
                if text:
                    story_texts.append(text)
    return chat_texts, story_texts


def build_golden_queries_payload(
    table: AutocompleteTable,
    queries: tuple[tuple[str, str], ...] = TEST_QUERIES,
) -> tuple[bytes, list[dict]]:
    if len(queries) != GOLDEN_CASE_COUNT:
        raise ValueError(f"expected {GOLDEN_CASE_COUNT} test queries, got {len(queries)}")
    payload = bytearray(struct.pack("<HH", GOLDEN_CASE_COUNT, GOLDEN_RECORD_BYTES))
    cases: list[dict] = []
    for prefix, prev_word in queries:
        prefix_bytes = prefix.lower().encode("ascii")
        prev_bytes = prev_word.lower().encode("ascii")
        if len(prefix_bytes) > MAX_WORD_BYTES or len(prev_bytes) > MAX_WORD_BYTES:
            raise ValueError(f"query {prefix!r}/{prev_word!r} exceeds {MAX_WORD_BYTES} bytes")
        expected_indices = table.lookup_suggestions(prefix, prev_word)
        record = bytearray()
        record.append(len(prefix_bytes))
        record.extend(prefix_bytes.ljust(MAX_WORD_BYTES, b"\x00"))
        record.append(len(prev_bytes))
        record.extend(prev_bytes.ljust(MAX_WORD_BYTES, b"\x00"))
        record.extend(struct.pack("<5H", *expected_indices))
        assert len(record) == GOLDEN_RECORD_BYTES
        payload.extend(record)
        cases.append(
            {
                "prefix": prefix,
                "prev_word": prev_word,
                "expected_indices": list(expected_indices),
                "expected_words": [
                    "" if idx >= len(table.words) else table.words[idx] for idx in expected_indices
                ],
                "bar_labels": list(table.format_bar_labels(expected_indices)),
            }
        )
    return bytes(payload), cases


def build_and_export_stage3_autocomplete(
    appvar_dir: Path = APPVAR_DIRECTORY,
    manifest_path: Path = MANIFEST_PATH,
) -> dict:
    chat_texts, story_texts = load_corpus_texts_for_autocomplete()
    table = build_autocomplete_table_from_texts(
        chat_texts=chat_texts,
        story_texts=story_texts,
        target_word_count=VOCABULARY_WORD_COUNT,
    )
    table_payload = pack_autocomplete_table_bytes(table)
    golden_payload, cases = build_golden_queries_payload(table)

    appvar_dir.mkdir(parents=True, exist_ok=True)
    convert_raw_bytes_to_archived_appvar(table_payload, "S3ACO", appvar_dir)
    convert_raw_bytes_to_archived_appvar(golden_payload, "S3ACG", appvar_dir)

    all_indices_le = b"".join(
        struct.pack("<5H", *case["expected_indices"]) for case in cases
    )
    all_bar_bytes = "|".join(
        ",".join(case["bar_labels"]) for case in cases
    ).encode("ascii")

    manifest = {
        "format_version": 1,
        "word_count": len(table.words),
        "suggestion_slots": SUGGESTION_SLOTS,
        "case_count": len(cases),
        "table_payload_bytes": len(table_payload),
        "golden_payload_bytes": len(golden_payload),
        "appvar_sha256": {
            "S3ACO": _sha256_hex(table_payload),
            "S3ACG": _sha256_hex(golden_payload),
        },
        "suggestions_fnv1a32_uint16_le": fnv1a_32(all_indices_le),
        "bar_labels_fnv1a32_ascii": fnv1a_32(all_bar_bytes),
        "top_25_words": list(table.words[:25]),
        "cases": cases,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    manifest = build_and_export_stage3_autocomplete()
    print(
        f"Exported S3ACO ({manifest['table_payload_bytes']} B, {manifest['word_count']} words) "
        f"and S3ACG ({manifest['golden_payload_bytes']} B, {manifest['case_count']} cases)."
    )


if __name__ == "__main__":
    main()

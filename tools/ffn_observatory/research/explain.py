"""O50 explain: bounded text for one saved record. It reads a JSONL records file and never runs a model.

Displayed fields, in order: prompt, gold, output, verdict, class. A field that is absent or null is printed as
"[missing: <field>]". Each field is capped, and the whole text is capped at max_characters; when text is cut, the
output ends with "[truncated: N characters omitted]" and never exceeds max_characters.

Only the standard library is imported. All counts are [host] character counts of the saved record.

Usage: python -m tools.ffn_observatory.research.explain RECORDS.jsonl ROW_ID [--max-characters N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROW_ID_FIELD = "row_id"
DISPLAYED_FIELDS = ("prompt", "gold", "output", "verdict", "class", "margin_split", "patch_result")
MINIMUM_MAX_CHARACTERS = 120
DEFAULT_MAX_CHARACTERS = 1200
FIELD_SHARE_DIVISOR = 4


def _find_single_record(records_path: Path, row_id: str) -> dict:
    matches: list[dict] = []
    with records_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{records_path}: line {line_number} is not valid JSON: {error}") from error
            if isinstance(record, dict) and ROW_ID_FIELD in record and str(record[ROW_ID_FIELD]) == row_id:
                matches.append(record)
    if not matches:
        raise ValueError(f"row_id {row_id!r} not found in {records_path}")
    if len(matches) > 1:
        raise ValueError(f"row_id {row_id!r} appears {len(matches)} times in {records_path}")
    return matches[0]


def _field_text(record: dict, field_name: str, field_character_limit: int) -> str:
    value = record.get(field_name)
    if value is None:
        return f"[missing: {field_name}]"
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if len(text) > field_character_limit:
        omitted = len(text) - field_character_limit
        text = text[:field_character_limit] + f" [field truncated: {omitted} characters omitted]"
    return text


def _truncation_marker(omitted_characters: int) -> str:
    return f"\n[truncated: {omitted_characters} characters omitted]"


def explain_record(records_path: Path, row_id: str, *, max_characters: int = DEFAULT_MAX_CHARACTERS) -> str:
    """Return bounded text describing one saved record. Raises ValueError on an unknown or ambiguous row."""
    if max_characters < MINIMUM_MAX_CHARACTERS:
        raise ValueError(f"max_characters must be at least {MINIMUM_MAX_CHARACTERS}, got {max_characters}")
    record = _find_single_record(records_path, str(row_id))
    field_character_limit = max(60, max_characters // FIELD_SHARE_DIVISOR)
    lines = [f"{ROW_ID_FIELD}: {row_id}"]
    for field_name in DISPLAYED_FIELDS:
        lines.append(f"{field_name}: {_field_text(record, field_name, field_character_limit)}")
    text = "\n".join(lines)
    if len(text) <= max_characters:
        return text
    reserved_marker = _truncation_marker(len(text))
    kept_characters = max_characters - len(reserved_marker)
    omitted_characters = len(text) - kept_characters
    return text[:kept_characters] + _truncation_marker(omitted_characters)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Explain one saved record without running a model.")
    parser.add_argument("records_path", type=Path)
    parser.add_argument("row_id")
    parser.add_argument("--max-characters", type=int, default=DEFAULT_MAX_CHARACTERS)
    arguments = parser.parse_args(argv)
    try:
        print(explain_record(arguments.records_path, arguments.row_id, max_characters=arguments.max_characters))
    except ValueError as error:
        print(f"explain: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Strict validation and ChatML-style serialization for Stage 3 conversations."""

from __future__ import annotations

import hashlib
import json
import re
from difflib import SequenceMatcher
from typing import Any

from reference.stage3_calc_evaluator import evaluate_expression_or_error

SPECIAL_TOKENS = ("<user>", "<bot>", "<end>", "<calc>", "</calc>", "<ste>", "<normal>")
_CALC_PATTERN = re.compile(r"<calc>(.*?)</calc>(-?\d+|ERR)", re.DOTALL)
_ANY_CALC_PATTERN = re.compile(r"<calc>.*?</calc>", re.DOTALL)
_PRODUCT_PATTERN = re.compile(
    r"\b(?:chatgpt|openai|claude|gemini|copilot|gpt[- ]?\d+(?:\.\d+)?|bard)\b",
    re.IGNORECASE,
)
_NORMALIZATION = str.maketrans(
    {"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "−": "-"}
)


class ConversationParseError(ValueError):
    """Model output is not a JSON array of conversation objects."""


def parse_generation_output(text: str) -> list[dict[str, Any]]:
    """Parse a final Codex message as an array, allowing one outer JSON code fence."""
    if not isinstance(text, str):
        raise ConversationParseError("generation output must be text")
    candidate = text.strip()
    if candidate.startswith("```json") and candidate.endswith("```"):
        candidate = candidate[7:-3].strip()
    elif candidate.startswith("```") and candidate.endswith("```"):
        candidate = candidate[3:-3].strip()
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ConversationParseError(f"invalid JSON: {exc.msg}") from exc
    if isinstance(parsed, dict):
        if set(parsed) != {"conversations"} or not isinstance(parsed["conversations"], list):
            raise ConversationParseError("object must contain only a conversations array")
        parsed = parsed["conversations"]
    if not isinstance(parsed, list):
        raise ConversationParseError("top-level value must be an array or conversations object")
    for record in parsed:
        if isinstance(record, dict) and isinstance(record.get("turns"), list):
            for turn in record["turns"]:
                if isinstance(turn, dict) and turn.get("style_after") is None:
                    turn.pop("style_after", None)
    return parsed


def normalize_text(text: str) -> str:
    """Normalize selected typographic characters; preserve the rest for validation."""
    return text.translate(_NORMALIZATION)


def _valid_conversation_shape(item: Any) -> bool:
    if not isinstance(item, dict) or item.get("style") not in ("ste", "normal"):
        return False
    if not isinstance(item.get("category"), str) or not isinstance(item.get("turns"), list):
        return False
    users = 0
    previous_role = "bot"
    for turn in item["turns"]:
        if not isinstance(turn, dict) or turn.get("role") not in ("user", "bot"):
            return False
        if not isinstance(turn.get("text"), str):
            return False
        if turn["role"] == previous_role:
            return False
        if turn["role"] == "user":
            users += 1
        elif "style_after" in turn:
            return False
        if "style_after" in turn and turn["style_after"] not in ("ste", "normal"):
            return False
        previous_role = turn["role"]
    return 1 <= users <= 4 and bool(item["turns"]) and item["turns"][-1]["role"] == "bot"


def _calc_results_match(text: str) -> bool:
    matches = list(_CALC_PATTERN.finditer(text))
    if (
        len(matches) != len(_ANY_CALC_PATTERN.findall(text))
        or text.count("<calc>") != len(matches)
        or text.count("</calc>") != len(matches)
    ):
        return False
    for match in matches:
        expression, written_result = match.groups()
        if evaluate_expression_or_error(expression) != written_result:
            return False
    return True


def _normalized_duplicate_key(conversation: dict[str, Any]) -> str:
    user_turns = [turn["text"].casefold() for turn in conversation["turns"] if turn["role"] == "user"]
    first_bot = next((turn["text"].casefold() for turn in conversation["turns"] if turn["role"] == "bot"), "")
    canonical = json.dumps([user_turns, first_bot], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def filter_conversations(
    records: list[Any], *, maximum_reply_words: int = 32, near_duplicate_threshold: float = 0.92
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter records in runbook order and return kept rows plus rejection counts."""
    if maximum_reply_words < 1:
        raise ValueError("maximum_reply_words must be positive")
    if not 0 < near_duplicate_threshold <= 1:
        raise ValueError("near_duplicate_threshold must be in (0, 1]")
    kept: list[dict[str, Any]] = []
    rejected: dict[str, int] = {}
    seen_hashes: set[str] = set()
    seen_text_keys: list[str] = []

    def reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    for source in records:
        if not _valid_conversation_shape(source):
            reject("malformed")
            continue
        row = {"style": source["style"], "category": source["category"], "turns": []}
        malformed_characters = False
        for turn in source["turns"]:
            normalized = normalize_text(turn["text"])
            if any(
                (ord(character) < 32 and character != "\n") or ord(character) > 126
                for character in normalized
            ):
                malformed_characters = True
                break
            copied_turn = {"role": turn["role"], "text": normalized}
            if "style_after" in turn:
                copied_turn["style_after"] = turn["style_after"]
            row["turns"].append(copied_turn)
        if malformed_characters:
            reject("non_ascii")
            continue
        if any(
            turn["role"] == "bot" and not _calc_results_match(turn["text"])
            for turn in row["turns"]
        ):
            reject("calc_mismatch")
            continue
        if any(
            turn["role"] == "bot" and len(turn["text"].split()) > maximum_reply_words
            for turn in row["turns"]
        ):
            reject("reply_too_long")
            continue
        if any(turn["role"] == "bot" and _PRODUCT_PATTERN.search(turn["text"]) for turn in row["turns"]):
            reject("product_mention")
            continue
        duplicate_hash = _normalized_duplicate_key(row)
        normalized_key = " ".join(
            [turn["text"].casefold() for turn in row["turns"] if turn["role"] == "user"]
            + [next((t["text"].casefold() for t in row["turns"] if t["role"] == "bot"), "")]
        )
        if duplicate_hash in seen_hashes or any(
            SequenceMatcher(None, normalized_key, prior).ratio() >= near_duplicate_threshold
            for prior in seen_text_keys
        ):
            reject("duplicate")
            continue
        seen_hashes.add(duplicate_hash)
        seen_text_keys.append(normalized_key)
        kept.append(row)
    return kept, rejected


def serialize_chatml(conversation: dict[str, Any]) -> str:
    """Serialize one validated conversation with style controls and explicit turn endings."""
    if not _valid_conversation_shape(conversation):
        raise ValueError("conversation does not match the Stage 3 schema")
    chunks = ["<ste>" if conversation["style"] == "ste" else "<normal>"]
    active_style = conversation["style"]
    style_change_pending = False
    for turn in conversation["turns"]:
        if turn["role"] == "user":
            chunks.extend(("<user>", turn["text"]))
            if "style_after" in turn:
                active_style = turn["style_after"]
                style_change_pending = True
        else:
            if style_change_pending:
                chunks.append("<ste>" if active_style == "ste" else "<normal>")
                style_change_pending = False
            chunks.extend(("<bot>", turn["text"], "<end>"))
    return "".join(chunks)

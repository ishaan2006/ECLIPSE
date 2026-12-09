"""O33 train/runtime tokenization parity: the training encoder vs the runtime injection encoder. [host]

Read-only. For one conversation, `compare_conversation_encodings` produces:
  - the training token stream (train/stage3_dataset.py: encode_conversation_with_bot_and_calc_mask), with its loss mask, and
  - the runtime-style token stream: the same segments, but each injected `<calc>` result is encoded the way
    the runtime injects it (train/stage3_dataset.py: encode_calc_result_tokens, leading token 929 stripped).
Differences are aligned (difflib), so one inserted token does not shift every later position into a false difference.

Versioned rules: `PARITY_RULE_VERSION` names the only intentional difference this module accepts,
a leading 929 that training inserts before an injected result. Any other 929 difference is `unexpected_929`;
any other difference is `unexplained_difference`. Both are reported as failures, never hidden.
Tokenizer pinning: the tokenizer fingerprint is the SHA-256 of the processor's serialized model. A comparison
between different tokenizers, or against a pinned hash that does not match, raises `TokenizerMismatchError`.
"""

from __future__ import annotations

import difflib
import hashlib
from collections.abc import Sequence
from typing import Any

from train.stage3_dataset import CALC_SPAN_RE, encode_calc_result_tokens, encode_conversation_with_bot_and_calc_mask

PARITY_RULE_VERSION = "o33-parity-v1"
LEADING_SPACE_TOKEN_ID = 929


class TokenizerMismatchError(ValueError):
    """Raised when the two encoders, or an encoder and its pinned hash, use different tokenizers."""


def tokenizer_fingerprint_sha256(processor: Any) -> str | None:
    """SHA-256 of the processor's serialized SentencePiece model, or None if the processor cannot provide it.

    None means "unknown", not a hash: a pin or a second tokenizer cannot be verified against it.
    """
    if not hasattr(processor, "serialized_model_proto"):
        return None
    return hashlib.sha256(processor.serialized_model_proto()).hexdigest()


def require_matching_tokenizers(
    training_processor: Any,
    runtime_processor: Any | None = None,
    expected_tokenizer_sha256: str | None = None,
) -> str | None:
    """Return the training fingerprint, or raise TokenizerMismatchError.

    With no runtime processor and no pin, nothing is checked (the fingerprint may be None). With either one,
    an unknown fingerprint is refused, because the comparison cannot be shown to use the same tokenizer.
    """
    training_fingerprint = tokenizer_fingerprint_sha256(training_processor)
    if runtime_processor is not None:
        runtime_fingerprint = tokenizer_fingerprint_sha256(runtime_processor)
        if training_fingerprint is None or runtime_fingerprint is None:
            raise TokenizerMismatchError("cannot verify tokenizer equality: a processor has no serialized model")
        if runtime_fingerprint != training_fingerprint:
            raise TokenizerMismatchError(
                "training and runtime tokenizer fingerprints differ; a direct token comparison would be misleading"
            )
    if expected_tokenizer_sha256 is not None:
        if training_fingerprint is None:
            raise TokenizerMismatchError("cannot verify the pinned tokenizer: processor has no serialized model")
        if expected_tokenizer_sha256 != training_fingerprint:
            raise TokenizerMismatchError(
                f"tokenizer fingerprint {training_fingerprint} does not match the pinned {expected_tokenizer_sha256}"
            )
    return training_fingerprint


def runtime_result_token_ids(result_str: str, processor: Any) -> list[int]:
    """Token ids for an injected result, as the runtime injects them (the standalone leading token 929 removed)."""
    return encode_calc_result_tokens(result_str, processor)


def runtime_style_token_records(conversation: dict[str, Any], processor: Any) -> list[dict[str, Any]]:
    """Runtime-style token stream with provenance: one record per token {token_id, source, text}.

    source is one of: style_marker, user_text, bot_marker, bot_text, calc_expression, calc_result, end.
    DUPLICATE_OF: train/stage3_dataset.py:encode_conversation_with_bot_and_calc_mask
    Mirrors the training encoder's segmentation exactly, except that injected result digits go through
    runtime_result_token_ids. If the training encoder's segmentation changes, this mirror must follow it.
    """
    records: list[dict[str, Any]] = []

    def encode_segment(text: str, source: str) -> None:
        if text:
            for token_id in processor.encode(text, out_type=int):
                records.append({"token_id": int(token_id), "source": source, "text": text})

    active_style = conversation["style"]
    encode_segment("<ste>" if active_style == "ste" else "<normal>", "style_marker")
    style_change_pending = False
    for turn in conversation["turns"]:
        if turn["role"] == "user":
            encode_segment(f"<user>{turn['text']}", "user_text")
            if turn.get("style_after") in ("ste", "normal"):
                active_style = turn["style_after"]
                style_change_pending = True
        else:
            if style_change_pending:
                encode_segment("<ste>" if active_style == "ste" else "<normal>", "style_marker")
                style_change_pending = False
            encode_segment("<bot>", "bot_marker")
            text = turn["text"]
            cursor = 0
            for match in CALC_SPAN_RE.finditer(text):
                if match.start() > cursor:
                    encode_segment(text[cursor : match.start()], "bot_text")
                encode_segment(match.group(1), "calc_expression")
                for token_id in runtime_result_token_ids(match.group(3), processor):
                    records.append({"token_id": int(token_id), "source": "calc_result", "text": match.group(3)})
                cursor = match.end()
            if cursor < len(text):
                encode_segment(text[cursor:], "bot_text")
            encode_segment("<end>", "end")
    return records


def runtime_style_token_ids(conversation: dict[str, Any], processor: Any) -> list[int]:
    """Token ids of runtime_style_token_records (kept for callers that need ids only)."""
    return [record["token_id"] for record in runtime_style_token_records(conversation, processor)]


def compare_token_sequences(training_token_ids: Sequence[int], runtime_token_ids: Sequence[int]) -> list[dict]:
    """Aligned differences. Each row has: index, status, training_token_id, runtime_token_id, and the two positions.

    status: "differs" (both present, different ids), "only_training" or "only_runtime" (an inserted/missing token).
    index is the training position when there is one, else the runtime position.
    """
    rows: list[dict] = []
    matcher = difflib.SequenceMatcher(a=list(training_token_ids), b=list(runtime_token_ids), autojunk=False)
    for operation, a_start, a_end, b_start, b_end in matcher.get_opcodes():
        if operation == "equal":
            continue
        common = min(a_end - a_start, b_end - b_start)
        for offset in range(common):
            rows.append(
                _difference_row(
                    "differs",
                    a_start + offset,
                    b_start + offset,
                    training_token_ids,
                    runtime_token_ids,
                )
            )
        for offset in range(common, a_end - a_start):
            rows.append(_difference_row("only_training", a_start + offset, None, training_token_ids, runtime_token_ids))
        for offset in range(common, b_end - b_start):
            rows.append(_difference_row("only_runtime", None, b_start + offset, training_token_ids, runtime_token_ids))
    return rows


def _difference_row(
    status: str,
    training_index: int | None,
    runtime_index: int | None,
    training_token_ids: Sequence[int],
    runtime_token_ids: Sequence[int],
) -> dict:
    return {
        "index": training_index if training_index is not None else runtime_index,
        "status": status,
        "training_index": training_index,
        "runtime_index": runtime_index,
        "training_token_id": None if training_index is None else int(training_token_ids[training_index]),
        "runtime_token_id": None if runtime_index is None else int(runtime_token_ids[runtime_index]),
    }


def _aligned_equal_pairs(training_token_ids: Sequence[int], runtime_token_ids: Sequence[int]) -> dict[int, int]:
    """Training index -> runtime index for every token the aligner matched as equal."""
    pairs: dict[int, int] = {}
    matcher = difflib.SequenceMatcher(a=list(training_token_ids), b=list(runtime_token_ids), autojunk=False)
    for operation, a_start, _a_end, b_start, b_end in matcher.get_opcodes():
        if operation == "equal":
            for offset in range(b_end - b_start):
                pairs[a_start + offset] = b_start + offset
    return pairs


def classify_differences(
    training_token_ids: Sequence[int],
    runtime_records: Sequence[dict[str, Any]],
    training_loss_mask: Sequence[float] | None = None,
) -> list[dict]:
    """Attach a named classification to every aligned difference. Intentional only under PARITY_RULE_VERSION.

    Intentional: a training-only 929 whose following training token aligns with the first token of an injected
    result (source calc_result) in the runtime stream. Everything else with a 929 is `unexpected_929`.
    Anything else is `unexplained_difference`. Training loss weight and runtime source are carried as provenance.
    """
    runtime_token_ids = [record["token_id"] for record in runtime_records]
    if training_loss_mask is not None and len(training_loss_mask) != len(training_token_ids):
        raise ValueError("training_loss_mask must match training_token_ids in length")
    pairs = _aligned_equal_pairs(training_token_ids, runtime_token_ids)
    classified = []
    for row in compare_token_sequences(training_token_ids, runtime_token_ids):
        classification = _classify_one(row, training_token_ids, runtime_records, pairs)
        row = dict(row)
        row["classification"] = classification
        row["is_intentional"] = classification.startswith(PARITY_RULE_VERSION)
        row["training_loss_weight"] = (
            None if row["training_index"] is None or training_loss_mask is None else float(training_loss_mask[row["training_index"]])
        )
        row["runtime_source"] = None if row["runtime_index"] is None else runtime_records[row["runtime_index"]]["source"]
        classified.append(row)
    return classified


def _classify_one(
    row: dict,
    training_token_ids: Sequence[int],
    runtime_records: Sequence[dict[str, Any]],
    pairs: dict[int, int],
) -> str:
    if row["status"] == "only_training" and row["training_token_id"] == LEADING_SPACE_TOKEN_ID:
        following_training_index = row["training_index"] + 1
        runtime_index = pairs.get(following_training_index)
        if runtime_index is not None and runtime_records[runtime_index]["source"] == "calc_result":
            starts_result = runtime_index == 0 or runtime_records[runtime_index - 1]["source"] != "calc_result"
            if starts_result:
                return f"{PARITY_RULE_VERSION}:leading_space_929_before_calc_result"
        return "unexpected_929"
    if LEADING_SPACE_TOKEN_ID in (row["training_token_id"], row["runtime_token_id"]):
        return "unexpected_929"
    return "unexplained_difference"


def compare_conversation_encodings(
    conversation: dict[str, Any],
    processor: Any,
    *,
    runtime_processor: Any | None = None,
    expected_tokenizer_sha256: str | None = None,
) -> dict[str, Any]:
    """Training vs runtime-style encodings of the same conversation, classified and version-stamped.

    Raises TokenizerMismatchError before any comparison when the tokenizers differ or a pin does not match.
    """
    fingerprint = require_matching_tokenizers(processor, runtime_processor, expected_tokenizer_sha256)
    training_example = encode_conversation_with_bot_and_calc_mask(conversation, processor)
    training_token_ids = list(training_example.token_ids)
    training_loss_mask = list(training_example.loss_mask)
    runtime_records = runtime_style_token_records(conversation, runtime_processor or processor)
    differences = classify_differences(training_token_ids, runtime_records, training_loss_mask)
    return {
        "parity_rule_version": PARITY_RULE_VERSION,
        "tokenizer_fingerprint_sha256": fingerprint,
        "training_token_ids": training_token_ids,
        "training_loss_mask": training_loss_mask,
        "runtime_token_ids": [record["token_id"] for record in runtime_records],
        "runtime_records": runtime_records,
        "differences": compare_token_sequences(training_token_ids, [record["token_id"] for record in runtime_records]),
        "classified_differences": differences,
        "unexpected_929_count": sum(1 for row in differences if row["classification"] == "unexpected_929"),
        "unexplained_difference_count": sum(
            1 for row in differences if row["classification"] == "unexplained_difference"
        ),
    }


def render_side_by_side(
    training_token_ids: Sequence[int],
    runtime_token_ids: Sequence[int],
    processor: Any | None = None,
) -> str:
    """Side-by-side text of only the differing tokens, plus a summary line. Equal tokens are counted, not printed."""
    differences = compare_token_sequences(training_token_ids, runtime_token_ids)
    summary = (
        f"{len(training_token_ids)} training tokens, {len(runtime_token_ids)} runtime tokens, "
        f"{len(differences)} differing position(s)"
    )
    lines = [
        summary,
        "status          training                runtime",
    ]
    for row in differences:
        lines.append(
            f"{row['status']:<15} {_cell(row['training_token_id'], processor):<23} "
            f"{_cell(row['runtime_token_id'], processor)}"
        )
    return "\n".join(lines)


def _cell(token_id: int | None, processor: Any | None) -> str:
    if token_id is None:
        return "-"
    if processor is None:
        return str(token_id)
    return f"{token_id} {processor.decode([token_id])!r}"

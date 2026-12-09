"""F71/R71 read-only tokenizer piece usage statistics over a caller-provided training snapshot."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence


def piece_usage_stats(
    token_sequences: Iterable[Sequence[int]],
    piece_text: Mapping[int, str],
    *,
    special_ids: Iterable[int] = (),
    control_ids: Iterable[int] = (),
    reserved_ids: Iterable[int] = (),
    required_fallback_ids: Iterable[int] = (),
    limit: int = 4,
) -> dict:
    """Count snapshot IDs, then return least-used eligible IDs; never mutates tokenizer assets."""
    if limit < 0:
        raise ValueError("limit must be non-negative")
    counts: Counter[int] = Counter()
    for sequence in token_sequences:
        counts.update(int(token) for token in sequence)
    excluded = set(map(int, special_ids)) | set(map(int, control_ids)) | set(map(int, reserved_ids)) | set(map(int, required_fallback_ids))
    ids = set(piece_text) | set(counts)
    eligible = [token for token in ids if token not in excluded and token in piece_text]
    eligible.sort(key=lambda token: (counts[token], token))
    return {
        "total_tokens": sum(counts.values()), "unique_observed_ids": len(counts),
        "excluded_ids": sorted(excluded),
        "least_used_eligible": [
            {"id": token, "piece": piece_text[token], "count": counts[token]}
            for token in eligible[:limit]
        ],
        "eligible_count": len(eligible), "label": "[host]",
        "disclaimer": "Frequency is not evidence that a piece is safe to remove; this report does not edit a tokenizer.",
    }


def preview_piece_replacements(
    current_tokenizer_fingerprint: str,
    replacements: Mapping[int, str],
    *,
    encoding_check: Callable[[Mapping[int, str]], bool],
    weight_compatibility: str,
) -> dict:
    """Describe a candidate tokenizer change without mutating or writing tokenizer assets.

    ``encoding_check`` receives the proposed ID-to-piece mapping and must return a boolean.
    Weight compatibility is recorded as an explicit handling plan, never inferred.
    """
    if not isinstance(current_tokenizer_fingerprint, str) or not current_tokenizer_fingerprint.strip():
        raise ValueError("current tokenizer fingerprint is required")
    if not replacements or any(isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0
                               for token_id in replacements):
        raise ValueError("replacements must map non-negative token IDs to non-empty pieces")
    if any(not isinstance(piece, str) or not piece for piece in replacements.values()):
        raise ValueError("replacement pieces must be non-empty strings")
    if not callable(encoding_check):
        raise TypeError("encoding_check must be callable")
    if not isinstance(weight_compatibility, str) or not weight_compatibility.strip():
        raise ValueError("weight_compatibility handling must be declared")
    payload = json.dumps({"parent": current_tokenizer_fingerprint,
                          "replacements": sorted(replacements.items())},
                         sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    fingerprint = hashlib.sha256(payload).hexdigest()
    passed = encoding_check(dict(replacements))
    if not isinstance(passed, bool):
        raise TypeError("encoding_check must return bool")
    return {
        "status": "previewed" if passed else "rejected_encoding_checks",
        "current_tokenizer_fingerprint": current_tokenizer_fingerprint,
        "proposed_tokenizer_fingerprint": fingerprint,
        "replacements": dict(sorted(replacements.items())),
        "encoding_checks_passed": passed,
        "weight_compatibility": weight_compatibility,
        "mutated_current_tokenizer": False,
        "label": "[host]",
    }

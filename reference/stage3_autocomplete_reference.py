"""S3-T13 integer reference for Stage 3 dictionary autocomplete and next-word prediction.

Builds a deterministic 2,500-word dictionary ranked by frequency (from chat training turns first,
supplemented by SimpleStories) plus a 5-slot next-word index table per word.
Both prefix lookup ("find top-5 words starting with prefix") and next-word lookup ("find top-5 words
following previous word when prefix is empty") are exact and deterministic.
"""

from __future__ import annotations

import re
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise

VOCABULARY_WORD_COUNT = 2500
MAX_WORD_BYTES = 15
SUGGESTION_SLOTS = 5
NO_SUGGESTION_INDEX = 0xFFFF
WORD_RECORD_BYTES = 16  # uint8 length + 15 ASCII bytes (zero-padded)
NEXT_WORD_RECORD_BYTES = 10  # 5 x uint16 LE word indices
HEADER_BYTES = 8  # magic b"S3AC", uint16 word_count, uint16 suggestion_slots

WORD_PATTERN = re.compile(r"[a-z]{1,15}")


@dataclass(frozen=True)
class AutocompleteTable:
    words: tuple[str, ...]
    next_word_indices: tuple[tuple[int, ...], ...]

    def lookup_suggestions(self, prefix: str, prev_word: str = "") -> tuple[int, ...]:
        """Return up to SUGGESTION_SLOTS word indices (padded with NO_SUGGESTION_INDEX).

        If `prefix` is non-empty, returns the first 5 words in frequency-rank order whose text
        starts with `prefix.lower()`.
        If `prefix` is empty and `prev_word` is in the dictionary, returns its precomputed
        next-word indices (falling back to top frequency words for empty slots).
        If both are empty or `prev_word` is unknown, returns the top 5 most frequent words `(0, 1, 2, 3, 4)`.
        """
        norm_prefix = prefix.strip().lower()
        if norm_prefix:
            matches: list[int] = []
            for idx, word in enumerate(self.words):
                if word.startswith(norm_prefix):
                    matches.append(idx)
                    if len(matches) == SUGGESTION_SLOTS:
                        break
            while len(matches) < SUGGESTION_SLOTS:
                matches.append(NO_SUGGESTION_INDEX)
            return tuple(matches)

        norm_prev = prev_word.strip().lower()
        if norm_prev:
            for idx, word in enumerate(self.words):
                if word == norm_prev:
                    return self.next_word_indices[idx]

        return tuple(range(min(SUGGESTION_SLOTS, len(self.words)))) + (NO_SUGGESTION_INDEX,) * max(
            0, SUGGESTION_SLOTS - len(self.words)
        )

    def format_bar_labels(self, suggestion_indices: tuple[int, ...]) -> tuple[str, ...]:
        """Format 5 suggestion labels for the calculator softkeys (`y=`, `window`, `zoom`, `trace`, `graph`)."""
        keys = ("Y=", "WIN", "ZM", "TRC", "GRF")
        labels: list[str] = []
        for key, word_idx in zip(keys, suggestion_indices, strict=True):
            word = "-" if word_idx == NO_SUGGESTION_INDEX or word_idx >= len(self.words) else self.words[word_idx]
            labels.append(f"{key}:{word[:6].upper()}")
        return tuple(labels)


def build_autocomplete_table_from_texts(
    chat_texts: list[str],
    story_texts: list[str],
    target_word_count: int = VOCABULARY_WORD_COUNT,
) -> AutocompleteTable:
    """Rank lowercased ASCII words by weighted frequency (chat weighted 20x + story count) and build bigrams."""
    word_scores: Counter[str] = Counter()
    bigram_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for text in chat_texts:
        tokens = WORD_PATTERN.findall(text.lower())
        for token in tokens:
            word_scores[token] += 20
        for left, right in pairwise(tokens):
            bigram_counts[left][right] += 20

    for text in story_texts:
        tokens = WORD_PATTERN.findall(text.lower())
        for token in tokens:
            word_scores[token] += 1
        for left, right in pairwise(tokens):
            bigram_counts[left][right] += 1

    ranked_words = sorted(word_scores.keys(), key=lambda w: (-word_scores[w], w))[:target_word_count]
    word_to_index = {word: idx for idx, word in enumerate(ranked_words)}

    next_indices_list: list[tuple[int, ...]] = []
    for word in ranked_words:
        candidates = [
            (count, -word_to_index[next_w], word_to_index[next_w])
            for next_w, count in bigram_counts[word].items()
            if next_w in word_to_index and next_w != word
        ]
        candidates.sort(reverse=True)
        chosen: list[int] = [idx for _, _, idx in candidates[:SUGGESTION_SLOTS]]
        for fallback_idx in range(len(ranked_words)):
            if len(chosen) >= SUGGESTION_SLOTS:
                break
            if fallback_idx not in chosen and ranked_words[fallback_idx] != word:
                chosen.append(fallback_idx)
        while len(chosen) < SUGGESTION_SLOTS:
            chosen.append(NO_SUGGESTION_INDEX)
        next_indices_list.append(tuple(chosen))

    return AutocompleteTable(words=tuple(ranked_words), next_word_indices=tuple(next_indices_list))


def pack_autocomplete_table_bytes(table: AutocompleteTable) -> bytes:
    """Serialize `AutocompleteTable` into the binary S3ACO AppVar payload."""
    word_count = len(table.words)
    payload = bytearray(struct.pack("<4sHH", b"S3AC", word_count, SUGGESTION_SLOTS))
    for word in table.words:
        encoded = word.encode("ascii")
        if len(encoded) < 1 or len(encoded) > MAX_WORD_BYTES:
            raise ValueError(f"word {word!r} length out of range 1..{MAX_WORD_BYTES}")
        payload.append(len(encoded))
        payload.extend(encoded.ljust(MAX_WORD_BYTES, b"\x00"))
    for next_row in table.next_word_indices:
        if len(next_row) != SUGGESTION_SLOTS:
            raise ValueError(f"expected {SUGGESTION_SLOTS} next-word indices, got {len(next_row)}")
        payload.extend(struct.pack("<5H", *next_row))
    return bytes(payload)


def unpack_autocomplete_table_bytes(payload: bytes) -> AutocompleteTable:
    """Deserialize binary S3ACO AppVar payload back into `AutocompleteTable`."""
    if len(payload) < HEADER_BYTES:
        raise ValueError("S3ACO payload shorter than header")
    magic, word_count, slots = struct.unpack_from("<4sHH", payload, 0)
    if magic != b"S3AC" or slots != SUGGESTION_SLOTS:
        raise ValueError(f"invalid S3ACO header: magic={magic!r}, slots={slots}")
    expected_bytes = HEADER_BYTES + word_count * (WORD_RECORD_BYTES + NEXT_WORD_RECORD_BYTES)
    if len(payload) != expected_bytes:
        raise ValueError(f"S3ACO size mismatch: got {len(payload)}, expected {expected_bytes}")
    words: list[str] = []
    offset = HEADER_BYTES
    for _ in range(word_count):
        length = payload[offset]
        word_bytes = payload[offset + 1 : offset + 1 + length]
        words.append(word_bytes.decode("ascii"))
        offset += WORD_RECORD_BYTES
    next_indices: list[tuple[int, ...]] = []
    for _ in range(word_count):
        row = struct.unpack_from("<5H", payload, offset)
        next_indices.append(tuple(int(x) for x in row))
        offset += NEXT_WORD_RECORD_BYTES
    return AutocompleteTable(words=tuple(words), next_word_indices=tuple(next_indices))

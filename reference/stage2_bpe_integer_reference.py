"""P5-T02.1: integer BPE encoder for the Stage 2 SentencePiece model (host integer reference, bit-exact oracle).

The calculator cannot read SentencePiece's protobuf model, so the exporter writes a plain table of
(piece bytes, integer score) per token ID. This module encodes text with that table using integer
arithmetic only and defines the order the calculator program S2TOK must follow:

  1. text -> UTF-8 symbols, with the SentencePiece escaping: each space becomes U+2581 and a U+2581 is
     prepended (add_dummy_prefix). Each UTF-8 character is one symbol.
  2. Repeat: among adjacent symbol pairs whose concatenation is a piece, take the pair with the highest
     score; on a tie take the leftmost pair. Merge it. Stop when no pair merges.
  3. Output the token ID of each remaining symbol.

Control pieces (IDs 0 to 2: unk, bos, eos) have an empty piece in the table, so they never match text.
A character that is not a piece on its own raises ValueError (fail fast; the golden prompts are chosen so
this never happens, and the test checks it).
"""

from dataclasses import dataclass

SENTENCEPIECE_SPACE_SYMBOL = "▁"
CONTROL_PIECE_COUNT = 3
MAXIMUM_PIECE_BYTES = 24
STAGE3_SPECIAL_TOKENS = ("<user>", "<bot>", "<end>", "<calc>", "</calc>", "<ste>", "<normal>")


@dataclass(frozen=True)
class BytePairVocabularyEntry:
    piece_utf8_bytes: bytes
    integer_score: int


def validate_vocabulary_entries(vocabulary_entries: list[BytePairVocabularyEntry]) -> None:
    if len(vocabulary_entries) < CONTROL_PIECE_COUNT + 1:
        raise ValueError(f"vocabulary has {len(vocabulary_entries)} entries, too few")
    for token_id, entry in enumerate(vocabulary_entries):
        if token_id < CONTROL_PIECE_COUNT:
            if entry.piece_utf8_bytes:
                raise ValueError(f"control token {token_id} must have an empty piece")
            continue
        if not 1 <= len(entry.piece_utf8_bytes) <= MAXIMUM_PIECE_BYTES:
            raise ValueError(f"token {token_id} piece has {len(entry.piece_utf8_bytes)} bytes, outside 1..24")
        if not -(2**15) <= entry.integer_score < 2**15:
            raise ValueError(f"token {token_id} score {entry.integer_score} does not fit int16")
    pieces = [entry.piece_utf8_bytes for entry in vocabulary_entries[CONTROL_PIECE_COUNT:]]
    if len(set(pieces)) != len(pieces):
        raise ValueError("two token IDs share the same piece; the table would be ambiguous")


def split_text_into_sentencepiece_symbols(
    text: str, special_tokens: tuple[str, ...] = ()
) -> list[bytes]:
    escaped_text = SENTENCEPIECE_SPACE_SYMBOL + text.replace(" ", SENTENCEPIECE_SPACE_SYMBOL)
    if not special_tokens:
        return [character.encode("utf-8") for character in escaped_text]
    ordered_specials = sorted(special_tokens, key=len, reverse=True)
    symbols: list[bytes] = []
    index = 0
    while index < len(escaped_text):
        matched_special = next(
            (token for token in ordered_specials if escaped_text.startswith(token, index)),
            None,
        )
        if matched_special is not None:
            symbols.append(matched_special.encode("utf-8"))
            index += len(matched_special)
        else:
            symbols.append(escaped_text[index].encode("utf-8"))
            index += 1
    return symbols


def encode_text_into_token_ids_with_integer_bpe(
    text: str,
    vocabulary_entries: list[BytePairVocabularyEntry],
    special_tokens: tuple[str, ...] = (),
) -> list[int]:
    validate_vocabulary_entries(vocabulary_entries)
    token_id_by_piece_bytes = {
        entry.piece_utf8_bytes: token_id
        for token_id, entry in enumerate(vocabulary_entries)
        if token_id >= CONTROL_PIECE_COUNT
    }
    symbols = split_text_into_sentencepiece_symbols(text, special_tokens=special_tokens)
    for symbol in symbols:
        if symbol not in token_id_by_piece_bytes:
            raise ValueError(f"character {symbol!r} has no single-character piece in the vocabulary")

    while True:
        best_merge_position = None
        best_merge_key = None
        for position in range(len(symbols) - 1):
            merged_piece = symbols[position] + symbols[position + 1]
            merged_token_id = token_id_by_piece_bytes.get(merged_piece)
            if merged_token_id is None:
                continue
            # Highest score first; on a tie, the leftmost pair (smaller position) first.
            candidate_key = (-vocabulary_entries[merged_token_id].integer_score, position)
            if best_merge_key is None or candidate_key < best_merge_key:
                best_merge_key = candidate_key
                best_merge_position = position
        if best_merge_position is None:
            break
        symbols[best_merge_position : best_merge_position + 2] = [
            symbols[best_merge_position] + symbols[best_merge_position + 1]
        ]

    return [token_id_by_piece_bytes[symbol] for symbol in symbols]


def decode_token_ids_with_integer_bpe(
    token_ids: list[int], vocabulary_entries: list[BytePairVocabularyEntry]
) -> str:
    validate_vocabulary_entries(vocabulary_entries)
    pieces: list[str] = []
    for token_id in token_ids:
        if not 0 <= token_id < len(vocabulary_entries):
            raise ValueError(f"token_id {token_id} out of range 0..{len(vocabulary_entries) - 1}")
        if token_id < CONTROL_PIECE_COUNT:
            continue
        pieces.append(vocabulary_entries[token_id].piece_utf8_bytes.decode("utf-8"))
    joined = "".join(pieces).removeprefix(SENTENCEPIECE_SPACE_SYMBOL)
    return joined.replace(SENTENCEPIECE_SPACE_SYMBOL, " ")


def load_vocabulary_entries_from_sentencepiece_model(model_path) -> list[BytePairVocabularyEntry]:
    """Reads the SentencePiece model once on the host. Scores must be integer-valued (checked)."""
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    entries = []
    for token_id in range(processor.get_piece_size()):
        if token_id < CONTROL_PIECE_COUNT:
            entries.append(BytePairVocabularyEntry(b"", 0))
            continue
        score = processor.get_score(token_id)
        if not float(score).is_integer():
            raise ValueError(f"token {token_id} score {score} is not an integer")
        entries.append(
            BytePairVocabularyEntry(processor.id_to_piece(token_id).encode("utf-8"), int(score))
        )
    validate_vocabulary_entries(entries)
    return entries

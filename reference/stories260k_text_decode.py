"""P3-T05.5 host reference for the on-screen text of program LLAMAI.

Must match calc/infer_llama_stories260k/src/main.c byte for byte: the tokenizer blob (LLTOK) holds, per token, one
length byte followed by the token bytes. Printable ASCII (0x20 to 0x7E) is shown as is; any other byte is shown as '?'.
"""

from reference.fnv1a_32 import fnv1a_32

TOKENIZER_TOKEN_COUNT = 512
REPLACEMENT_CHARACTER_ASCII = ord("?")


def read_tokenizer_entry_offsets(tokenizer_blob: bytes) -> tuple[list[int], int]:
    """Return the start offset of each token's length byte, and the total number of bytes used by the blob."""
    offsets = []
    offset = 0
    for token_index in range(TOKENIZER_TOKEN_COUNT):
        if offset >= len(tokenizer_blob):
            raise ValueError(f"tokenizer blob ends before token {token_index}")
        offsets.append(offset)
        offset += 1 + tokenizer_blob[offset]
    if offset > len(tokenizer_blob):
        raise ValueError(f"tokenizer blob is truncated: needs {offset} bytes, has {len(tokenizer_blob)}")
    return offsets, offset


def screen_bytes_for_token_ids(tokenizer_blob: bytes, token_ids: list[int]) -> bytes:
    offsets, _ = read_tokenizer_entry_offsets(tokenizer_blob)
    screen_bytes = bytearray()
    for token_id in token_ids:
        if not 0 <= token_id < TOKENIZER_TOKEN_COUNT:
            raise ValueError(f"token id {token_id} outside the vocabulary")
        start = offsets[token_id]
        length = tokenizer_blob[start]
        for byte_value in tokenizer_blob[start + 1 : start + 1 + length]:
            printable = 0x20 <= byte_value <= 0x7E
            screen_bytes.append(byte_value if printable else REPLACEMENT_CHARACTER_ASCII)
    return bytes(screen_bytes)


def text_checksum_for_token_ids(tokenizer_blob: bytes, token_ids: list[int]) -> tuple[int, int]:
    """Return (byte count, FNV-1a 32 of the screen bytes), the two values LLAMAI records."""
    screen_bytes = screen_bytes_for_token_ids(tokenizer_blob, token_ids)
    return len(screen_bytes), fnv1a_32(screen_bytes)

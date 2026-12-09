"""FNV-1a 32-bit hash, the checksum used for golden outputs and calculator results (same constants as in C)."""


def fnv1a_32(data: bytes) -> int:
    hash_value = 0x811C9DC5
    for byte_value in data:
        hash_value ^= byte_value
        hash_value = (hash_value * 0x01000193) & 0xFFFFFFFF
    return hash_value

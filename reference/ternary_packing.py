"""Byte packings of ternary codes in {-1, 0, +1} (P4-T07, E015). Host reference; the calculator must decode the same bytes.

Two packings are compared in E015:
  2-bit slots:      one code per 2 bits. Slot value 0b00 = 0, 0b01 = +1, 0b10 = -1 (0b11 is invalid).
                    Four codes per byte, code k in bits 2*(k % 4) .. 2*(k % 4) + 1 of byte k // 4 (little-endian).
  5 trits per byte: five codes per byte as a base-3 number, digit = code + 1, code k of a group of five has weight 3**k.
                    Values 0..242 are used; 243..255 are invalid. The last group is padded with code 0.
"""

import numpy as np

TWO_BIT_SLOTS_PER_BYTE = 4
TRITS_PER_BYTE = 5
TRIT_VALUES_PER_BYTE = 3**TRITS_PER_BYTE
TERNARY_CODE_FOR_TWO_BIT_SLOT_VALUE = np.array([0, 1, -1], dtype=np.int8)
INVALID_TWO_BIT_SLOT_VALUE = 0b11


def _check_codes_are_ternary(ternary_codes_flat) -> np.ndarray:
    codes = np.asarray(ternary_codes_flat)
    if codes.ndim != 1:
        raise ValueError(f"ternary codes must be a flat vector, got shape {codes.shape}")
    if not np.isin(codes, (-1, 0, 1)).all():
        raise ValueError("ternary codes must be in {-1, 0, +1}")
    return codes.astype(np.int64)


def pack_ternary_codes_into_two_bit_slots(ternary_codes_flat) -> np.ndarray:
    codes = _check_codes_are_ternary(ternary_codes_flat)
    if codes.size % TWO_BIT_SLOTS_PER_BYTE:
        raise ValueError(f"number of codes {codes.size} is not a multiple of {TWO_BIT_SLOTS_PER_BYTE}")
    slot_values = np.where(codes == 1, 0b01, np.where(codes == -1, 0b10, 0b00)).astype(np.uint8)
    slots_by_byte = slot_values.reshape(-1, TWO_BIT_SLOTS_PER_BYTE)
    shifts = (2 * np.arange(TWO_BIT_SLOTS_PER_BYTE)).astype(np.uint8)
    return np.bitwise_or.reduce(slots_by_byte << shifts[None, :], axis=1).astype(np.uint8)


def unpack_two_bit_slots_into_ternary_codes(packed_bytes, number_of_codes: int) -> np.ndarray:
    packed = np.asarray(packed_bytes, dtype=np.uint8)
    if number_of_codes % TWO_BIT_SLOTS_PER_BYTE:
        raise ValueError(f"number of codes {number_of_codes} is not a multiple of {TWO_BIT_SLOTS_PER_BYTE}")
    if packed.size != number_of_codes // TWO_BIT_SLOTS_PER_BYTE:
        raise ValueError(f"expected {number_of_codes // TWO_BIT_SLOTS_PER_BYTE} bytes, got {packed.size}")
    shifts = (2 * np.arange(TWO_BIT_SLOTS_PER_BYTE)).astype(np.uint8)
    slot_values = (packed[:, None] >> shifts[None, :]) & 0b11
    slot_values = slot_values.reshape(-1)
    if (slot_values == INVALID_TWO_BIT_SLOT_VALUE).any():
        raise ValueError("invalid 2-bit slot value 0b11 found in packed ternary weights")
    return TERNARY_CODE_FOR_TWO_BIT_SLOT_VALUE[slot_values]


def pack_ternary_codes_into_five_trits_per_byte(ternary_codes_flat) -> np.ndarray:
    codes = _check_codes_are_ternary(ternary_codes_flat)
    padding = (-codes.size) % TRITS_PER_BYTE
    digits = np.concatenate([codes + 1, np.zeros(padding, dtype=np.int64)]).reshape(-1, TRITS_PER_BYTE)
    powers_of_three = 3 ** np.arange(TRITS_PER_BYTE)
    return (digits * powers_of_three[None, :]).sum(axis=1).astype(np.uint8)


def unpack_five_trits_per_byte_into_ternary_codes(packed_bytes, number_of_codes: int) -> np.ndarray:
    packed = np.asarray(packed_bytes, dtype=np.int64)
    expected_bytes = -(-number_of_codes // TRITS_PER_BYTE)
    if packed.size != expected_bytes:
        raise ValueError(f"expected {expected_bytes} bytes for {number_of_codes} codes, got {packed.size}")
    if (packed >= TRIT_VALUES_PER_BYTE).any():
        raise ValueError("byte value >= 243 found in 5-trit packed ternary weights")
    digits = np.zeros((packed.size, TRITS_PER_BYTE), dtype=np.int64)
    remaining = packed.copy()
    for trit_index in range(TRITS_PER_BYTE):
        digits[:, trit_index] = remaining % 3
        remaining //= 3
    return (digits.reshape(-1)[:number_of_codes] - 1).astype(np.int8)

"""Round trips and rejections for the two ternary byte packings (P4-T07, E015)."""

import numpy as np
import pytest

from reference.ternary_packing import (
    pack_ternary_codes_into_five_trits_per_byte,
    pack_ternary_codes_into_two_bit_slots,
    unpack_five_trits_per_byte_into_ternary_codes,
    unpack_two_bit_slots_into_ternary_codes,
)


def test_two_bit_slots_known_bytes_little_endian_within_byte():
    # codes 1, -1, 0, 1 -> slots 01, 10, 00, 01 -> bits (from high to low) 01 00 10 01 = 0b01001001 = 0x49
    packed = pack_ternary_codes_into_two_bit_slots(np.array([1, -1, 0, 1], dtype=np.int8))
    assert packed.tolist() == [0x49]


def test_two_bit_slots_round_trip_random_codes():
    generator = np.random.default_rng(1)
    codes = generator.integers(-1, 2, size=1024).astype(np.int8)
    packed = pack_ternary_codes_into_two_bit_slots(codes)
    assert packed.size == 256
    assert np.array_equal(unpack_two_bit_slots_into_ternary_codes(packed, codes.size), codes)


def test_two_bit_slots_reject_invalid_slot_value():
    with pytest.raises(ValueError, match="0b11"):
        unpack_two_bit_slots_into_ternary_codes(np.array([0b11], dtype=np.uint8), 4)


def test_two_bit_slots_reject_non_ternary_codes_and_bad_length():
    with pytest.raises(ValueError, match="-1, 0, \\+1"):
        pack_ternary_codes_into_two_bit_slots(np.array([2, 0, 0, 0]))
    with pytest.raises(ValueError, match="multiple of 4"):
        pack_ternary_codes_into_two_bit_slots(np.array([1, 0, 0]))


def test_five_trits_known_values():
    # all -1 -> digits 0 -> value 0; all +1 -> digits 2 -> value 2*(1+3+9+27+81) = 242
    assert pack_ternary_codes_into_five_trits_per_byte(np.full(5, -1, dtype=np.int8)).tolist() == [0]
    assert pack_ternary_codes_into_five_trits_per_byte(np.full(5, 1, dtype=np.int8)).tolist() == [242]


def test_five_trits_round_trip_with_padding():
    generator = np.random.default_rng(2)
    codes = generator.integers(-1, 2, size=1003).astype(np.int8)
    packed = pack_ternary_codes_into_five_trits_per_byte(codes)
    assert packed.size == 201
    assert np.array_equal(unpack_five_trits_per_byte_into_ternary_codes(packed, codes.size), codes)


def test_five_trits_reject_values_outside_243():
    with pytest.raises(ValueError, match="243"):
        unpack_five_trits_per_byte_into_ternary_codes(np.array([243], dtype=np.uint8), 5)


def test_five_trits_use_fewer_bytes_than_two_bit_slots():
    codes = np.zeros(1000, dtype=np.int8)
    assert pack_ternary_codes_into_five_trits_per_byte(codes).size == 200
    assert pack_ternary_codes_into_two_bit_slots(codes).size == 250

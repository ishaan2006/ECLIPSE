import struct

import pytest

from tools.eclipse_result_block_decoder import (
    RESULT_BLOCK_TOTAL_SIZE_BYTES,
    ResultBlockDecodingError,
    decode_result_block_from_ram_dump,
)


def build_synthetic_block(run_status, entries, fatal_message=b"", fatal_value=0):
    block = bytearray(RESULT_BLOCK_TOTAL_SIZE_BYTES)
    block[0:8] = b"ECLRSLT1"
    block[8] = run_status
    block[9] = len(entries)
    block[10:10 + len(fatal_message)] = fatal_message
    struct.pack_into("<I", block, 42, fatal_value)
    for index, (name, value) in enumerate(entries):
        offset = 46 + index * 20
        block[offset:offset + len(name)] = name
        struct.pack_into("<I", block, offset + 16, value)
    return bytes(block)


def test_complete_block_found_inside_larger_dump():
    dump = b"\xAA" * 777 + build_synthetic_block(1, [(b"test_value", 12345)]) + b"\x00" * 100
    assert decode_result_block_from_ram_dump(dump) == {"run_status": "COMPLETE", "entries": {"test_value": 12345}}


def test_no_magic_returns_none():
    assert decode_result_block_from_ram_dump(b"\x00" * 5000) is None


def test_fatal_error_fields_decoded():
    dump = build_synthetic_block(2, [], b"result block full", 64)
    decoded = decode_result_block_from_ram_dump(dump)
    assert decoded["run_status"] == "FATAL_ERROR"
    assert decoded["fatal_error_message"] == "result block full"
    assert decoded["fatal_error_offending_value"] == 64


def test_truncated_block_fails_fast():
    with pytest.raises(ResultBlockDecodingError):
        decode_result_block_from_ram_dump(build_synthetic_block(1, [])[:500])


def test_entry_count_over_maximum_fails_fast():
    block = bytearray(build_synthetic_block(1, []))
    block[9] = 65
    with pytest.raises(ResultBlockDecodingError):
        decode_result_block_from_ram_dump(bytes(block))

"""Decode the ECLIPSE result block from a RAM dump (layout of eclipse_result_block_t, little endian, packed).

Layout assumption (VERIFY against a calculator build, see P1-T02): no padding.
  0   magic 8 bytes "ECLRSLT1"
  8   run_status u8
  9   number_of_valid_entries u8
  10  fatal_error_message 32 bytes
  42  fatal_error_offending_value u32
  46  entries[64] each: name 16 bytes + value u32 (20 bytes)
Total 1326 bytes.
"""
import struct

RESULT_BLOCK_MAGIC_BYTES = b"ECLRSLT1"
RESULT_BLOCK_MAXIMUM_ENTRIES = 64
RESULT_BLOCK_TOTAL_SIZE_BYTES = 46 + RESULT_BLOCK_MAXIMUM_ENTRIES * 20
RUN_STATUS_NAMES = {0: "RUNNING", 1: "COMPLETE", 2: "FATAL_ERROR"}


class ResultBlockDecodingError(ValueError):
    pass


def find_result_block_offset_in_ram_dump(ram_dump_bytes):
    magic_offset = ram_dump_bytes.find(RESULT_BLOCK_MAGIC_BYTES)
    if magic_offset < 0:
        return None
    if magic_offset + RESULT_BLOCK_TOTAL_SIZE_BYTES > len(ram_dump_bytes):
        raise ResultBlockDecodingError("magic found but block is truncated by end of dump")
    return magic_offset


def decode_result_block_bytes(block_bytes):
    if len(block_bytes) < RESULT_BLOCK_TOTAL_SIZE_BYTES:
        raise ResultBlockDecodingError(f"need {RESULT_BLOCK_TOTAL_SIZE_BYTES} bytes, got {len(block_bytes)}")
    if block_bytes[:8] != RESULT_BLOCK_MAGIC_BYTES:
        raise ResultBlockDecodingError("magic bytes missing")
    run_status_code = block_bytes[8]
    if run_status_code not in RUN_STATUS_NAMES:
        raise ResultBlockDecodingError(f"unknown run_status {run_status_code}")
    number_of_valid_entries = block_bytes[9]
    if number_of_valid_entries > RESULT_BLOCK_MAXIMUM_ENTRIES:
        raise ResultBlockDecodingError(f"entry count {number_of_valid_entries} exceeds maximum")
    fatal_message = block_bytes[10:42].split(b"\0", 1)[0].decode("ascii")
    (fatal_offending_value,) = struct.unpack_from("<I", block_bytes, 42)
    entries = {}
    for entry_index in range(number_of_valid_entries):
        entry_offset = 46 + entry_index * 20
        name = block_bytes[entry_offset:entry_offset + 16].split(b"\0", 1)[0].decode("ascii")
        (value,) = struct.unpack_from("<I", block_bytes, entry_offset + 16)
        if name in entries:
            raise ResultBlockDecodingError(f"duplicate measurement name {name!r}")
        entries[name] = value
    decoded = {"run_status": RUN_STATUS_NAMES[run_status_code], "entries": entries}
    if run_status_code == 2:
        decoded["fatal_error_message"] = fatal_message
        decoded["fatal_error_offending_value"] = fatal_offending_value
    return decoded


def decode_result_block_from_ram_dump(ram_dump_bytes):
    block_offset = find_result_block_offset_in_ram_dump(ram_dump_bytes)
    if block_offset is None:
        return None
    return decode_result_block_bytes(ram_dump_bytes[block_offset:block_offset + RESULT_BLOCK_TOTAL_SIZE_BYTES])

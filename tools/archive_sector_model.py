"""Sector model of the calculator archive, measured in CEmu (E026, docs/cemu_archive_packing.md). Host only.

Each archived .8xv must lie inside one 64 KB flash sector. Files are placed in send order (next-fit): a file joins the
current sector if it fits in the rest of it, otherwise a new sector starts and the tail is lost.
Label: CEmu-standin-rom (the rule was measured on the stand-in ROM; the device is open).
"""

SECTOR_BYTES = 65536
USABLE_SECTORS_IN_CEMU_STANDIN_ROM = 42  # E026: refusals at 42 (name series) and 126 files (17 KB series)


def count_sectors_next_fit(file_sizes_in_send_order: list[int], overhead_bytes: int = 0) -> int:
    """Sectors used when files are placed in send order. Raises if one file cannot fit in a sector."""
    sectors_used = 0
    remaining_in_current_sector = 0
    for file_size in file_sizes_in_send_order:
        need = file_size + overhead_bytes
        if need > SECTOR_BYTES:
            raise ValueError(f"file of {file_size} bytes cannot fit in one {SECTOR_BYTES}-byte sector")
        if need > remaining_in_current_sector:
            sectors_used += 1
            remaining_in_current_sector = SECTOR_BYTES
        remaining_in_current_sector -= need
    return sectors_used


def align_size(size: int, alignment_bytes: int = 1) -> int:
    """Align size upwards to the given alignment boundary. Raises if alignment_bytes < 1 or size < 0."""
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError(f"size must be a non-negative integer: {size!r}")
    if isinstance(alignment_bytes, bool) or not isinstance(alignment_bytes, int) or alignment_bytes < 1:
        raise ValueError(f"alignment_bytes must be a positive integer >= 1: {alignment_bytes!r}")
    remainder = size % alignment_bytes
    return size if remainder == 0 else size + (alignment_bytes - remainder)


def simulate_sector_packing(
    file_sizes_in_send_order: list[int],
    overhead_bytes: int = 0,
    usable_sectors: int = USABLE_SECTORS_IN_CEMU_STANDIN_ROM,
) -> dict:
    """Simulate next-fit sector allocation and return detailed sector packing and slack.

    Label: [CEmu-standin-rom] when usable_sectors is USABLE_SECTORS_IN_CEMU_STANDIN_ROM, otherwise [host].
    """
    for file_size in file_sizes_in_send_order:
        if isinstance(file_size, bool) or not isinstance(file_size, int) or file_size < 0:
            raise ValueError(f"file_size must be a non-negative integer: {file_size!r}")
    if isinstance(overhead_bytes, bool) or not isinstance(overhead_bytes, int) or overhead_bytes < 0:
        raise ValueError(f"overhead_bytes must be a non-negative integer: {overhead_bytes!r}")
    if isinstance(usable_sectors, bool) or not isinstance(usable_sectors, int) or usable_sectors < 1:
        raise ValueError(f"usable_sectors must be a positive integer: {usable_sectors!r}")

    sectors: list[dict] = []
    remaining_in_current_sector = 0

    for idx, file_size in enumerate(file_sizes_in_send_order):
        need = file_size + overhead_bytes
        if need > SECTOR_BYTES:
            raise ValueError(
                f"file at index {idx} of {file_size} bytes (need {need} bytes) cannot fit in one {SECTOR_BYTES}-byte sector"
            )
        if need > remaining_in_current_sector:
            if sectors:
                sectors[-1]["slack_bytes"] = remaining_in_current_sector
            remaining_in_current_sector = SECTOR_BYTES - need
            sectors.append({
                "sector_index": len(sectors),
                "file_indices": [idx],
                "file_sizes": [file_size],
                "used_bytes": need,
                "slack_bytes": remaining_in_current_sector,
            })
        else:
            sectors[-1]["file_indices"].append(idx)
            sectors[-1]["file_sizes"].append(file_size)
            sectors[-1]["used_bytes"] += need
            remaining_in_current_sector -= need
            sectors[-1]["slack_bytes"] = remaining_in_current_sector

    sectors_used = len(sectors)
    total_payload_bytes = sum(file_sizes_in_send_order)
    total_allocated_flash_bytes = sectors_used * SECTOR_BYTES
    sector_slack_bytes = total_allocated_flash_bytes - total_payload_bytes

    return {
        "sectors_used": sectors_used,
        "usable_sectors": usable_sectors,
        "fits_standin_rom": sectors_used <= usable_sectors,
        "total_payload_bytes": total_payload_bytes,
        "total_allocated_flash_bytes": total_allocated_flash_bytes,
        "sector_slack_bytes": sector_slack_bytes,
        "sector_details": sectors,
    }


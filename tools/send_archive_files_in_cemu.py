"""Send archived AppVars to headless CEmu one at a time, in the order given, and stop at the first refusal.

Used by the archive-capacity experiments (E026, E027). E025 keeps its own copy as the record of how it was measured.
Labels: callers must label results "CEmu-standin-rom" when the stand-in ROM is used.
"""

from pathlib import Path

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, CemuRunError, HeadlessCemuSession

BOOT_MILLISECONDS = 3000
SLICE_MILLISECONDS = 1000


def send_archive_files_until_first_refusal(rom_path: Path, files: list[Path], stderr_log_path: Path) -> list[tuple]:
    """One (file_name, file_size_bytes, accepted, refusal_text) per file tried. The first refusal ends the list."""
    session = HeadlessCemuSession(rom_path, DEFAULT_CEMU_HEADLESS_PATH, stderr_log_path)
    outcomes = []
    try:
        session.command("status")
        session.command(f"run {BOOT_MILLISECONDS}")
        for file_path in files:
            file_size_bytes = file_path.stat().st_size
            try:
                session.command(f"send-file archive {file_path.resolve()}")
                session.command(f"run {SLICE_MILLISECONDS}")
                outcomes.append((file_path.name, file_size_bytes, True, ""))
            except CemuRunError as refusal:
                outcomes.append((file_path.name, file_size_bytes, False, str(refusal)[-60:]))
                break
    finally:
        session.close()
    return outcomes

"""Write raw bytes as archived AppVars with CEdev's convbin. Shared by the host packers for calculator data."""

import subprocess
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CONVBIN_PATH = REPOSITORY_ROOT / "CEdev/bin/convbin"
MAXIMUM_APPVAR_PAYLOAD_BYTES = 65512


def convert_raw_bytes_to_archived_appvar(raw_bytes: bytes, appvar_name: str, output_directory: Path) -> Path:
    """Write <name>.bin and <name>.8xv (archived) into output_directory. Returns the .8xv path."""
    if len(appvar_name) > 8:
        raise ValueError(f"TI-OS variable names are at most 8 characters: {appvar_name!r}")
    if len(raw_bytes) > MAXIMUM_APPVAR_PAYLOAD_BYTES:
        raise ValueError(f"{appvar_name} is {len(raw_bytes)} bytes; an AppVar holds at most {MAXIMUM_APPVAR_PAYLOAD_BYTES}")
    if not CONVBIN_PATH.is_file():
        raise FileNotFoundError(f"convbin not found at {CONVBIN_PATH}")
    raw_path = output_directory / f"{appvar_name}.bin"
    appvar_path = output_directory / f"{appvar_name}.8xv"
    raw_path.write_bytes(raw_bytes)
    subprocess.run(
        [str(CONVBIN_PATH), "-j", "bin", "-k", "8xv", "-n", appvar_name, "-r", "-i", str(raw_path), "-o", str(appvar_path)],
        check=True,
    )
    return appvar_path

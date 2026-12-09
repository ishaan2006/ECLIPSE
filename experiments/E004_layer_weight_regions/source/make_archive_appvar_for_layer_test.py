"""Write the 16384-byte archived AppVar ECLAY read by BENCHLAY (E004, P3-T01).

The byte formula matches weight_pattern_byte() in calc/bench_layer_weight_regions/src/main.c. It is also the
formula the host reference uses for the weights (reference/dense_layer_int8_checksum.py).
Output: build/E004/ECLAY.8xv, converted with CEdev's convbin (archived flag -r).
"""
import subprocess
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CONVBIN_PATH = REPOSITORY_ROOT / "CEdev/bin/convbin"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "build/E004"
ARCHIVE_APPVAR_NAME = "ECLAY"
ARCHIVE_APPVAR_LENGTH_BYTES = 256 * 64  # must match LAYER_WEIGHT_BYTES in calc/bench_layer_weight_regions/src/main.c


def build_weight_pattern_bytes(length_bytes):
    if length_bytes <= 0:
        raise ValueError(f"length_bytes must be positive, got {length_bytes}")
    return bytes((index * 13 + (index >> 8) * 5 + 3) & 0xFF for index in range(length_bytes))


def main():
    if not CONVBIN_PATH.is_file():
        raise FileNotFoundError(f"convbin not found at {CONVBIN_PATH}; install CEdev v15.0 into ~/TIG1/CEdev")
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    raw_path = OUTPUT_DIRECTORY / f"{ARCHIVE_APPVAR_NAME}.bin"
    appvar_path = OUTPUT_DIRECTORY / f"{ARCHIVE_APPVAR_NAME}.8xv"
    raw_path.write_bytes(build_weight_pattern_bytes(ARCHIVE_APPVAR_LENGTH_BYTES))
    subprocess.run(
        [str(CONVBIN_PATH), "-j", "bin", "-k", "8xv", "-n", ARCHIVE_APPVAR_NAME, "-r", "-i", str(raw_path), "-o", str(appvar_path)],
        check=True,
    )
    if appvar_path.stat().st_size < ARCHIVE_APPVAR_LENGTH_BYTES:
        raise ValueError(f"{appvar_path} is smaller than the raw pattern")
    print(appvar_path)


if __name__ == "__main__":
    main()

"""Build the ECLCHAT computed-CAS overlay: link the CAS to run from VRAM (0xD40000) and pack it into archived
AppVars ECLCAS0, ECLCAS1, ... (see calc/infer_stage3_chat/src/stage3_cas_overlay.h for the layout).

    python tools/build_stage3_cas_overlay.py [--output-directory calc/infer_stage3_chat/bin]
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calculator_appvar_io import convert_raw_bytes_to_archived_appvar

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CEDEV = REPOSITORY_ROOT / "CEdev"
PROGRAM_DIRECTORY = REPOSITORY_ROOT / "calc/infer_stage3_chat"
SOURCE_DIRECTORY = PROGRAM_DIRECTORY / "src"
OVERLAY_DIRECTORY = PROGRAM_DIRECTORY / "cas_overlay"
OVERLAY_MAGIC = b"ECLCAS01"
OVERLAY_PART_BYTES = 65000  # STAGE3_CAS_OVERLAY_PART_BYTES
OVERLAY_BASE_ADDRESS = 0xD40000
OVERLAY_LIMIT_ADDRESS = 0xD63280 - 8192
C_SOURCES = [
    SOURCE_DIRECTORY / "stage3_cas.c",
    SOURCE_DIRECTORY / "stage3_mini_printf.c",
    OVERLAY_DIRECTORY / "cas_overlay_main.c",
]
LIBRARIES = ["lib/crt/libcrt.a", "lib/softfloat/libsoftfloat.a", "lib/libc/libc_os.a", "lib/ce/libce.a"]


def run_tool(arguments: list) -> None:
    result = subprocess.run([str(a) for a in arguments], check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{Path(str(arguments[0])).name} failed:\n{result.stdout}{result.stderr}")


def build_cas_overlay_image_bytes(work_directory: Path) -> bytes:
    objects = []
    for source in C_SOURCES:
        assembly = work_directory / (source.stem + ".s")
        run_tool([
            CEDEV / "bin/ez80-clang", "-nostdinc", "-isystem", CEDEV / "include", f"-I{SOURCE_DIRECTORY}",
            "-D__TICE__=1", "-DECLIPSE_CAS_OVERLAY=1", "-Oz", "-Wall", "-Wextra", "-Werror",
            "-ffunction-sections", "-fdata-sections", "-fno-inline-functions", "-mllvm", "-z80-gas-style",
            "-fno-addrsig", "-Dsnprintf=eclipse_mini_snprintf", "-Dvsnprintf=eclipse_mini_vsnprintf",
            "-S", source, "-o", assembly,
        ])
        objects.append(assembly)
    objects.append(OVERLAY_DIRECTORY / "cas_overlay_header.S")
    object_paths = []
    for assembly in objects:
        object_path = work_directory / (assembly.stem + ".o")
        run_tool([CEDEV / "binutils/bin/z80-none-elf-as", "-march=ez80+full", assembly, "-o", object_path])
        object_paths.append(object_path)
    elf_path = work_directory / "cas_overlay.elf"
    run_tool([
        CEDEV / "binutils/bin/z80-none-elf-ld", "--gc-sections", "-T", OVERLAY_DIRECTORY / "cas_overlay.ld",
        "-Map", work_directory / "cas_overlay.map", *object_paths,
        "--start-group", *[CEDEV / library for library in LIBRARIES], "--end-group", "-o", elf_path,
    ])
    binary_path = work_directory / "cas_overlay.bin"
    run_tool([CEDEV / "binutils/bin/z80-none-elf-objcopy", "-O", "binary", "-R", ".bss", elf_path, binary_path])
    image = binary_path.read_bytes()
    if image[:8] != OVERLAY_MAGIC:
        raise ValueError(f"overlay image does not start with its header: {image[:8]!r}")
    image_bytes = int.from_bytes(image[8:11], "little")
    bss_start = int.from_bytes(image[11:14], "little")
    bss_bytes = int.from_bytes(image[14:17], "little")
    if image_bytes != len(image):
        raise ValueError(f"header says {image_bytes} image bytes but the binary has {len(image)}")
    if bss_start + bss_bytes > OVERLAY_LIMIT_ADDRESS:
        raise ValueError(f"overlay ends at {bss_start + bss_bytes:#x}, past the stack limit {OVERLAY_LIMIT_ADDRESS:#x}")
    return image


def write_cas_overlay_appvars(output_directory: Path) -> list:
    output_directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        image = build_cas_overlay_image_bytes(Path(temporary))
        (output_directory / "cas_overlay.map").write_bytes((Path(temporary) / "cas_overlay.map").read_bytes())
    parts = [image[i:i + OVERLAY_PART_BYTES] for i in range(0, len(image), OVERLAY_PART_BYTES)]
    if len(parts) > 3:
        raise ValueError(f"overlay needs {len(parts)} AppVars; the loader reads at most 3")
    paths = [convert_raw_bytes_to_archived_appvar(part, f"ECLCAS{i}", output_directory) for i, part in enumerate(parts)]
    bss_bytes = int.from_bytes(image[14:17], "little")
    print(f"CAS overlay: image {len(image)} bytes + bss {bss_bytes} bytes "
          f"(ends at {OVERLAY_BASE_ADDRESS + len(image) + bss_bytes:#x}, limit {OVERLAY_LIMIT_ADDRESS:#x}), "
          f"{len(parts)} AppVars")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-directory", type=Path, default=PROGRAM_DIRECTORY / "bin")
    arguments = parser.parse_args()
    write_cas_overlay_appvars(arguments.output_directory)


if __name__ == "__main__":
    main()

"""tools/package_stage3_device_bundle.py - S3-T25 Package Stage 3 Device Bundle.

Creates build/stage3_device_bundle/ with:
- ECLCHAT.8xp (device build) and its split-program AppVars when present
- 38 weight AppVars (S3W00.8xv .. S3W37.8xv)
- S3TAB.8xv (activation tables)
- S3TKN.8xv (tokenizer vocabulary)
- S3ACO.8xv (autocomplete dictionary)
- ECLCAS0.8xv, ECLCAS1.8xv, ... (the computed CAS, run from VRAM: tools/build_stage3_cas_overlay.py)
- README.md (transfer and usage instructions)
- manifest.json (file list, sizes, hashes, and sector simulation)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from tools.archive_sector_model import (
    USABLE_SECTORS_IN_CEMU_STANDIN_ROM,
    simulate_sector_packing,
)
from tools.build_stage3_cas_overlay import write_cas_overlay_appvars

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUNDLE_DIR = REPO_ROOT / "build/stage3_device_bundle"
DEVICE_BIN = REPO_ROOT / "calc/infer_stage3_chat/bin_device/ECLCHAT.8xp"
APPVAR_S3_DIR = REPO_ROOT / "build/S3-T21"
TOKENIZER_APPVAR = REPO_ROOT / "build/S3-T07/S3TKN.8xv"
AUTOCOMPLETE_APPVAR = REPO_ROOT / "build/S3-T13/S3ACO.8xv"


def package_device_bundle(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    for pattern in ("S3W*.8xv", "ECLCHAT.8xp.*.8xv", "ECLCAS*.8xv"):
        for stale in output_dir.glob(pattern):
            stale.unlink()

    s3_manifest = json.loads((APPVAR_S3_DIR / "manifest.json").read_text(encoding="utf-8"))
    weight_appvar_count = sum(1 for k in s3_manifest.get("appvars", {}) if k.startswith("S3W"))

    # Split-program parts from an older, larger build are left in bin_device/ by the toolchain: skip them.
    program_parts = sorted(part for part in DEVICE_BIN.parent.glob(f"{DEVICE_BIN.name}.*.8xv")
                           if part.stat().st_mtime >= DEVICE_BIN.stat().st_mtime)
    cas_overlay_parts = write_cas_overlay_appvars(DEVICE_BIN.parent)
    files_to_copy = [DEVICE_BIN, *program_parts, *cas_overlay_parts]
    # Weight AppVars
    for i in range(weight_appvar_count):
        name = f"S3W{i:02d}.8xv"
        src = APPVAR_S3_DIR / name
        if not src.exists():
            raise FileNotFoundError(f"Missing {src}")
        files_to_copy.append(src)

    # Tables
    tab_src = APPVAR_S3_DIR / "S3TAB.8xv"
    if not tab_src.exists():
        raise FileNotFoundError(f"Missing {tab_src}")
    files_to_copy.append(tab_src)

    # Tokenizer
    if not TOKENIZER_APPVAR.exists():
        raise FileNotFoundError(f"Missing {TOKENIZER_APPVAR}")
    files_to_copy.append(TOKENIZER_APPVAR)

    # Autocomplete
    if not AUTOCOMPLETE_APPVAR.exists():
        raise FileNotFoundError(f"Missing {AUTOCOMPLETE_APPVAR}")
    files_to_copy.append(AUTOCOMPLETE_APPVAR)

    manifest_files = {}
    archived_appvar_sizes = []

    for src in files_to_copy:
        dest = output_dir / src.name
        shutil.copy2(src, dest)
        size = dest.stat().st_size
        sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        manifest_files[dest.name] = {
            "size_bytes": size,
            "sha256": sha,
            "target": "RAM" if dest.suffix == ".8xp" else "ARCHIVE",
        }
        if dest.suffix == ".8xv":
            archived_appvar_sizes.append(size)

    sector_sim = simulate_sector_packing(
        archived_appvar_sizes,
        overhead_bytes=0,
        usable_sectors=USABLE_SECTORS_IN_CEMU_STANDIN_ROM,
    )

    last_w = f"S3W{weight_appvar_count - 1:02d}.8xv"
    part_names = ", ".join(f"`{part.name}`" for part in program_parts)
    parts_line = f"- **Program payload:** {part_names}\n" if program_parts else ""
    readme_content = f"""# ECLIPSE Stage 3 Calculator Device Bundle

This folder contains the Stage 3 device bundle for the **TI-84 Plus CE** graphing calculator. The device build also requires LibLoad and FileIOC in Archive.

## Bundle Summary
- **Program:** `ECLCHAT.8xp` ({manifest_files['ECLCHAT.8xp']['size_bytes']:,} bytes)
{parts_line}- **Model Weights & Activation Tables:** {weight_appvar_count} grouped INT4 weight AppVars (`S3W00.8xv` .. `{last_w}`) + `S3TAB.8xv`
- **Tokenizer:** `S3TKN.8xv` (1,024-token vocabulary and piece table)
- **Autocomplete Dictionary:** `S3ACO.8xv` (2,500 frequency-ranked words + next-word predictions)
- **Math engine:** `ECLCAS0.8xv`.. (computed CAS; copied into video memory for each math command, so the screen
  shows a blank frame with a thin bar while it runs)
- **Total Archived Flash Sectors Used:** {sector_sim['sectors_used']} / {USABLE_SECTORS_IN_CEMU_STANDIN_ROM} (comfortably fits Flash budget)
- **Total Bundle Size:** {sum(m['size_bytes'] for m in manifest_files.values()):,} bytes

## Installation Instructions (Using TI Connect CE or TiLP)
1. Connect your TI-84 Plus CE to your computer via mini-USB.
2. Open **TI Connect CE** (macOS/Windows) or **TiLP** (Linux/macOS).
3. Open Calculator Explorer. If LibLoad and FileIOC are missing, send `libload.8xv` and `fileioc.8xv` to **Archive**.
4. Send every top-level `.8xv` file to **Archive**, including the two split program payloads when present. Enable replacement for existing files with the same name.
5. Send `ECLCHAT.8xp` to **RAM**, replacing any existing copy.

## Running ECLCHAT with the installed arTIfiCE shell
1. On the calculator, press `[prgm]`.
2. Select `A` (**arTIfiCE**) and press `[enter]` twice to launch the arTIfiCE shell.
3. Inside the shell, select `ECLCHAT` and press `[enter]`.
*(On older OS <= 5.4 only: from the home screen run `Asm(prgmECLCHAT)` via `[2nd]` `[catalog]` `Asm(`.)*

## Controls
- **Typing:**
  - Press `[alpha]` to toggle letter input mode (`[A]` indicator appears on screen).
  - Press `[del]` to backspace.
  - Numbers and standard math operators `+ - * / ( )` work directly on keypad.
- **Autocomplete Suggestions:**
  - The bottom bar shows predictions on softkeys: `Y=`, `WINDOW`, `ZOOM`, `TRACE`, `GRAPH`.
  - Press any softkey to immediately insert the suggested word into the input line.
- **Style Toggle:**
  - Press `[mode]` to toggle between **STE** (Short, direct) and **STEP** (method hints).
- **Send Message:**
  - Press `[enter]` to send your query to the assistant.
  - The model streams its response; math queries inside `<calc>` tags are automatically parsed, evaluated by the integer CAS, and injected.
- **Exit:**
  - Press `[clear]` to exit back to TI-OS.
"""
    readme_path = output_dir / "README.md"
    readme_path.write_text(readme_content, encoding="utf-8")

    manifest = {
        "bundle_name": "stage3_device_bundle_v1",
        "file_count": len(manifest_files),
        "total_bytes": sum(m["size_bytes"] for m in manifest_files.values()),
        "archived_appvar_count": len(archived_appvar_sizes),
        "sectors_used": sector_sim["sectors_used"],
        "sectors_budget": USABLE_SECTORS_IN_CEMU_STANDIN_ROM,
        "files": manifest_files,
        "sector_simulation": sector_sim,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    args = parser.parse_args()

    manifest = package_device_bundle(args.output_dir)
    print(f"Device bundle created at {args.output_dir}:")
    print(f"  Files: {manifest['file_count']}")
    print(f"  Total size: {manifest['total_bytes']:,} bytes")
    print(f"  Flash sectors: {manifest['sectors_used']} / {manifest['sectors_budget']}")


if __name__ == "__main__":
    main()

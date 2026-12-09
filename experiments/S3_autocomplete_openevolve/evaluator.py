"""OpenEvolve evaluator for the Stage 3 softkey dictionary autocomplete (calc/stage3_autocomplete, S3AUTO).

Each candidate is built with CEdev in its own work folder and run in CEmu (OS 5.8.2 ROM, arTIfiCE state) against
the 100 golden prefix / next-word cases in build/S3-T13. A candidate scores 0 unless mismatch_count == 0 and both
FNV-1a hashes equal golden/stage3_autocomplete/manifest.json.

Score = 0.7 * (baseline lookup cycles / candidate lookup cycles) + 0.3 * (baseline .8xp bytes / candidate bytes).
lookup_cycles is Timer 2 (48 MHz) summed over the 100 lookup_suggestions_for_query calls [CEmu]. main() cannot be
edited, so any index the candidate builds is built inside the timed calls.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))

from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu  # noqa: E402

PROGRAM_DIRECTORY = REPOSITORY_ROOT / "calc/stage3_autocomplete"
COMMON_LIBRARY_DIRECTORY = REPOSITORY_ROOT / "calc/eclipse_common"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/S3-T13"
GOLDEN_MANIFEST_PATH = REPOSITORY_ROOT / "golden/stage3_autocomplete/manifest.json"
CANDIDATE_WORK_ROOT = REPOSITORY_ROOT / "build/S3_autocomplete_openevolve/candidates"
REAL_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
ARTIFICE_STATE_PATH = REPOSITORY_ROOT / "eclipse_private/cemu_state_headless_artifice.ce"
CEDEV_BIN_DIRECTORY = REPOSITORY_ROOT / "CEdev/bin"

LAUNCH_KEY_SEQUENCE = "prgm,delay:300,enter,delay:300,enter,delay:1500,enter"
EMULATED_MILLISECOND_BUDGET = 120_000
ROM_LABEL = "CEmu-ti84ce-os5.8.2"
EXPECTED_CASE_COUNT = 100

# Seed measured 2026-11-18 [CEmu-ti84ce-os5.8.2], identical across two runs.
BASELINE_LOOKUP_CPU_CYCLES = 96_895_487
BASELINE_BINARY_BYTES = 3_922


def count_loops_bounded_by_full_word_count(source_text: str) -> int:
    """Static marker for linear dictionary scans: loops inside the EVOLVE block whose bound is EXPECTED_WORD_COUNT."""
    match = re.search(r"// EVOLVE-BLOCK-START(.*?)// EVOLVE-BLOCK-END", source_text, re.S)
    block_text = match.group(1) if match else source_text
    return len(re.findall(r"(?:for|while)\s*\([^)]*EXPECTED_WORD_COUNT", block_text))


def build_candidate_program(candidate_path: Path, work_directory: Path) -> Path:
    if work_directory.exists():
        shutil.rmtree(work_directory)
    program_copy = work_directory / "stage3_autocomplete"
    shutil.copytree(PROGRAM_DIRECTORY, program_copy, ignore=shutil.ignore_patterns("bin", "obj*", "*.orig"))
    shutil.copytree(COMMON_LIBRARY_DIRECTORY, work_directory / "eclipse_common")
    shutil.copy(candidate_path, program_copy / "src/main.c")
    environment = dict(os.environ)
    environment["PATH"] = f"{CEDEV_BIN_DIRECTORY}:{environment.get('PATH', '')}"
    build_result = subprocess.run(
        ["make", "-C", str(program_copy)], capture_output=True, text=True, env=environment, timeout=60
    )
    built_program_path = program_copy / "bin/S3AUTO.8xp"
    if build_result.returncode != 0 or not built_program_path.is_file():
        raise RuntimeError(f"build failed: {(build_result.stderr or build_result.stdout)[-400:]}")
    return built_program_path


def evaluate(program_path: str) -> dict:
    candidate_path = Path(program_path)
    if not candidate_path.is_file():
        return {"combined_score": 0.0, "bit_exact": False, "reason": "missing candidate file"}
    source_text = candidate_path.read_text(encoding="utf-8")
    linear_scan_loops = count_loops_bounded_by_full_word_count(source_text)
    digest = hashlib.sha256(source_text.encode("utf-8")).hexdigest()[:16]
    work_directory = CANDIDATE_WORK_ROOT / digest
    try:
        built_program_path = build_candidate_program(candidate_path, work_directory)
        binary_bytes = built_program_path.stat().st_size
        cemu_result = run_calculator_program_in_cemu(
            REAL_ROM_PATH,
            [built_program_path],
            LAUNCH_KEY_SEQUENCE,
            work_directory=work_directory / "cemu",
            rom_label=ROM_LABEL,
            max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
            archive_files_to_send=sorted(APPVAR_DIRECTORY.glob("*.8xv")),
            state_path=ARTIFICE_STATE_PATH,
        )
    except Exception as error:  # build failure, CEmu timeout, crash: all score 0
        return {"combined_score": 0.0, "bit_exact": False, "linear_scan_loops": linear_scan_loops,
                "reason": f"{type(error).__name__}: {str(error)[:400]}"}

    manifest = json.loads(GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = cemu_result.get("entries", {})
    is_bit_exact = (
        cemu_result.get("run_status") == "COMPLETE"
        and entries.get("case_count") == EXPECTED_CASE_COUNT
        and entries.get("mismatch_count") == 0
        and entries.get("sugg_fnv1a32") == manifest["suggestions_fnv1a32_uint16_le"]
        and entries.get("bar_fnv1a32") == manifest["bar_labels_fnv1a32_ascii"]
        and entries.get("lookup_cycles", 0) > 0
    )
    if not is_bit_exact:
        return {"combined_score": 0.0, "bit_exact": False, "binary_bytes": binary_bytes,
                "linear_scan_loops": linear_scan_loops,
                "reason": f"golden check failed: status={cemu_result.get('run_status')} entries={entries}"}

    lookup_cycles = entries["lookup_cycles"]
    combined_score = round(
        0.7 * BASELINE_LOOKUP_CPU_CYCLES / lookup_cycles + 0.3 * BASELINE_BINARY_BYTES / binary_bytes, 4
    )
    return {
        "combined_score": combined_score,
        "bit_exact": True,
        "lookup_cycles": lookup_cycles,
        "binary_bytes": binary_bytes,
        "linear_scan_loops": linear_scan_loops,
        "reason": f"100/100 golden cases, lookup_cycles={lookup_cycles} [CEmu], binary={binary_bytes}B, "
                  f"full-dictionary loops={linear_scan_loops}",
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(sys.argv[1]), indent=2))

"""S3-K1 Dense INT8 kernel evaluator in headless CEmu ([CEmu-ti84ce-os5.8.2])."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.fnv1a_32 import fnv1a_32
from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

CALC_PROGRAM_DIRECTORY = REPOSITORY_ROOT / "calc/stage3_kernel_bakeoff"
COMMON_LIBRARY_DIRECTORY = REPOSITORY_ROOT / "calc/eclipse_common"
MLT_ASM_SOURCE = REPOSITORY_ROOT / "calc/infer_mnist_int8_mlp/asm/dot_row_mlt.s"
EXPERIMENT_BUILD_ROOT = REPOSITORY_ROOT / "build/S3_k1_dense_kernel"
CANDIDATE_WORK_ROOT = EXPERIMENT_BUILD_ROOT / "candidates"

APPVAR_DIRECTORY = EXPERIMENT_BUILD_ROOT / "appvars"
REAL_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
ARTIFICE_STATE_PATH = REPOSITORY_ROOT / "eclipse_private/cemu_state_headless_artifice.ce"
CEDEV_BIN_DIRECTORY = REPOSITORY_ROOT / "CEdev/bin"

LAUNCH_KEY_SEQUENCE = "prgm,delay:300,enter,delay:300,enter,delay:1500,enter"
SEED_MEDIAN_TICKS = 36322  # Measured seed on OS 5.8.2 Python ROM [CEmu-ti84ce-os5.8.2]
EMULATED_MILLISECOND_BUDGET = 120_000
ROM_LABEL = "CEmu-ti84ce-os5.8.2"

COPY_IGNORE_PATTERNS = ("bin", "bin_device", "obj*", "__pycache__")


def compute_sha256_of_file(file_path: Path) -> str:
    return hashlib.sha256(Path(file_path).read_bytes()).hexdigest()


def build_candidate_program(candidate_c_path: Path, candidate_work_directory: Path) -> tuple[Path, int]:
    if candidate_work_directory.exists():
        shutil.rmtree(candidate_work_directory)
    candidate_calc_directory = candidate_work_directory / "calc"
    shutil.copytree(
        CALC_PROGRAM_DIRECTORY,
        candidate_calc_directory / "stage3_kernel_bakeoff",
        ignore=shutil.ignore_patterns(*COPY_IGNORE_PATTERNS),
    )
    shutil.copytree(
        COMMON_LIBRARY_DIRECTORY,
        candidate_calc_directory / "eclipse_common",
        ignore=shutil.ignore_patterns(*COPY_IGNORE_PATTERNS),
    )
    asm_dest = candidate_calc_directory / "infer_mnist_int8_mlp/asm/dot_row_mlt.s"
    asm_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MLT_ASM_SOURCE, asm_dest)

    program_directory = candidate_calc_directory / "stage3_kernel_bakeoff"
    shutil.copyfile(candidate_c_path, program_directory / "src/main.c")

    build_environment = dict(os.environ)
    build_environment["PATH"] = f"{CEDEV_BIN_DIRECTORY}:{build_environment.get('PATH', '')}"
    build_result = subprocess.run(
        ["make", "-C", str(program_directory)],
        env=build_environment,
        capture_output=True,
        text=True,
        check=False,
    )
    built_program_path = program_directory / "bin/S3KERN.8xp"
    if build_result.returncode != 0 or not built_program_path.is_file():
        raise RuntimeError((build_result.stderr + "\n" + build_result.stdout).strip()[-2500:])
    return built_program_path, built_program_path.stat().st_size


def evaluate(program_path: str | Path) -> dict:
    candidate_path = Path(program_path)
    digest = compute_sha256_of_file(candidate_path)[:16]
    work_dir = CANDIDATE_WORK_ROOT / digest
    built_program_path, binary_bytes = build_candidate_program(candidate_path, work_dir)
    appvar_paths = sorted(APPVAR_DIRECTORY.glob("*.8xv"))
    cemu_result = run_calculator_program_in_cemu(
        REAL_ROM_PATH,
        [built_program_path],
        LAUNCH_KEY_SEQUENCE,
        work_directory=work_dir / "cemu",
        rom_label=ROM_LABEL,
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=appvar_paths,
        state_path=ARTIFICE_STATE_PATH,
    )
    entries = cemu_result["entries"]
    if cemu_result.get("run_status") != "COMPLETE" or entries.get("k1_mism", 1) != 0:
        return {"combined_score": 0.0, "bit_exact": False, "entries": entries}
    detail = {}
    if "output_hash" in entries:
        fixture = (APPVAR_DIRECTORY / "K1IN.bin").read_bytes()
        if len(fixture) != 260 + 4 * 1600:
            raise ValueError("Unexpected K1IN layout")
        expected_hash = fnv1a_32(fixture[-3200:])
        if entries["output_hash"] != expected_hash:
            raise ValueError("K1 output hash differs from the reference")
        detail = {
            "output_fnv1a32": f"{expected_hash:08x}",
            "samples_ticks": [entries[f"ticks{i:02}"] for i in range(1, 32)],
        }
    ticks = int(entries["k1_ticks"])
    return {
        **detail,
        "combined_score": round(float(SEED_MEDIAN_TICKS) / float(ticks), 4),
        "bit_exact": True,
        "median_ticks": ticks,
        "min_ticks": int(entries["k1_min"]),
        "max_ticks": int(entries["k1_max"]),
        "ms_per_pass": round(ticks * 1000.0 / 32768.0, 2),
        "binary_bytes": binary_bytes,
    }


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "initial_program.c"
    print(json.dumps(evaluate(target), indent=2))

"""S3-MoE Evaluator: 6-layer MoE router (4x256) + up (256x256) + Top-32 sparse down (256x32) = 448,512 MACs."""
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

from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

CALC_PROGRAM_DIRECTORY = REPOSITORY_ROOT / "calc/stage3_kernel_bakeoff"
COMMON_LIBRARY_DIRECTORY = REPOSITORY_ROOT / "calc/eclipse_common"
MLT_ASM_SOURCE = REPOSITORY_ROOT / "calc/infer_mnist_int8_mlp/asm/dot_row_mlt.s"
EXPERIMENT_BUILD_ROOT = REPOSITORY_ROOT / "build/S3_moe_expert_bench"
CANDIDATE_WORK_ROOT = EXPERIMENT_BUILD_ROOT / "candidates"
APPVARS_DIR = EXPERIMENT_BUILD_ROOT / "appvars"
REAL_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
ARTIFICE_STATE_PATH = REPOSITORY_ROOT / "eclipse_private/cemu_state_headless_artifice.ce"
CEDEV_BIN_DIRECTORY = REPOSITORY_ROOT / "CEdev/bin"

LAUNCH_KEY_SEQUENCE = "prgm,delay:300,enter,delay:300,enter,delay:2500,enter"
SEED_MEDIAN_TICKS = 41343  # Measured seed on OS 5.8.2 Python ROM [CEmu-ti84ce-os5.8.2]
ROM_LABEL = "CEmu-ti84ce-os5.8.2"
COPY_IGNORE_PATTERNS = ("bin", "bin_device", "obj*", "__pycache__")
APPVAR_NAMES = ("MOER.8xv", "MOEU0.8xv", "MOEU1.8xv", "MOED0.8xv", "MOED1.8xv", "MOEIN.8xv")


def evaluate(program_path: str | Path) -> dict:
    candidate_path = Path(program_path)
    source_bytes = candidate_path.read_bytes()
    candidate_hash = hashlib.sha256(source_bytes).hexdigest()[:16]
    work_dir = CANDIDATE_WORK_ROOT / candidate_hash
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    calc_dir = work_dir / "calc"
    shutil.copytree(CALC_PROGRAM_DIRECTORY, calc_dir / "stage3_kernel_bakeoff",
                    ignore=shutil.ignore_patterns(*COPY_IGNORE_PATTERNS))
    shutil.copytree(COMMON_LIBRARY_DIRECTORY, calc_dir / "eclipse_common",
                    ignore=shutil.ignore_patterns(*COPY_IGNORE_PATTERNS))
    asm_dest = calc_dir / "infer_mnist_int8_mlp/asm/dot_row_mlt.s"
    asm_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MLT_ASM_SOURCE, asm_dest)

    prog_dir = calc_dir / "stage3_kernel_bakeoff"
    shutil.copyfile(candidate_path, prog_dir / "src/main.c")

    env = dict(os.environ)
    env["PATH"] = f"{CEDEV_BIN_DIRECTORY}:{env.get('PATH', '')}"
    b_res = subprocess.run(["make", "-C", str(prog_dir)], env=env, capture_output=True, text=True, check=False)
    built = prog_dir / "bin/S3KERN.8xp"
    if b_res.returncode != 0 or not built.is_file():
        return {"combined_score": 0.0, "bit_exact": False, "error": (b_res.stderr + b_res.stdout)[-1500:]}

    archive_files = [APPVARS_DIR / name for name in APPVAR_NAMES]
    cemu_res = run_calculator_program_in_cemu(
        REAL_ROM_PATH, [built], LAUNCH_KEY_SEQUENCE,
        work_directory=work_dir / "cemu", rom_label=ROM_LABEL,
        max_emulated_milliseconds=60_000, archive_files_to_send=archive_files,
        state_path=ARTIFICE_STATE_PATH,
    )
    entries = cemu_res["entries"]
    mism = int(entries["moe_mism"])
    ticks = int(entries["moe_ticks"])
    bit_exact = mism == 0
    speedup = float(SEED_MEDIAN_TICKS) / float(max(1, ticks)) if bit_exact else 0.0
    return {
        "combined_score": round(speedup, 4),
        "bit_exact": bit_exact,
        "mismatches": mism,
        "median_ticks": ticks,
        "min_ticks": int(entries["moe_min"]),
        "max_ticks": int(entries["moe_max"]),
        "ms_per_pass": round(ticks * 1000.0 / 32768.0, 2),
        "binary_bytes": built.stat().st_size,
    }


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "initial_program.c"
    print(json.dumps(evaluate(target), indent=2))

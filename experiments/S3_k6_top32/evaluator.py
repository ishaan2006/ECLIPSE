"""S3-K6 Top-32 selection evaluator in headless CEmu ([CEmu-ti84ce-os5.8.2])."""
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

from tools.run_calculator_program_in_cemu import CemuRunError, run_calculator_program_in_cemu

try:
    from openevolve.evaluation_result import EvaluationResult
except ImportError:
    EvaluationResult = None

CALC_PROGRAM_DIRECTORY = REPOSITORY_ROOT / "calc/stage3_kernel_bakeoff"
COMMON_LIBRARY_DIRECTORY = REPOSITORY_ROOT / "calc/eclipse_common"
MLT_ASM_SOURCE = REPOSITORY_ROOT / "calc/infer_mnist_int8_mlp/asm/dot_row_mlt.s"
EXPERIMENT_BUILD_ROOT = REPOSITORY_ROOT / "build/S3_k6_top32"
CANDIDATE_WORK_ROOT = EXPERIMENT_BUILD_ROOT / "candidates"
REAL_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
ARTIFICE_STATE_PATH = REPOSITORY_ROOT / "eclipse_private/cemu_state_headless_artifice.ce"
CEDEV_BIN_DIRECTORY = REPOSITORY_ROOT / "CEdev/bin"

LAUNCH_KEY_SEQUENCE = "prgm,delay:300,enter,delay:300,enter,delay:1500,enter"
SEED_MEDIAN_TICKS = 10154  # Measured seed on OS 5.8.2 Python ROM [CEmu-ti84ce-os5.8.2]
ROM_LABEL = "CEmu-ti84ce-os5.8.2"
COPY_IGNORE_PATTERNS = ("bin", "bin_device", "obj*", "__pycache__")


def evaluate(program_path: str | Path):
    candidate_path = Path(program_path)
    digest = hashlib.sha256(candidate_path.read_bytes()).hexdigest()[:16]
    work_dir = CANDIDATE_WORK_ROOT / digest
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_path = work_dir / "eval_cache.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return EvaluationResult(metrics=cached["metrics"], artifacts=cached["artifacts"]) if EvaluationResult else cached["metrics"]

    calc_dir = work_dir / "calc"
    if calc_dir.exists():
        shutil.rmtree(calc_dir)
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
        metrics = {"combined_score": 0.0, "bit_exact": 0.0}
        artifacts = {"status": "build_failed", "error": (b_res.stderr + b_res.stdout)[-1500:]}
    else:
        try:
            cemu_res = run_calculator_program_in_cemu(
                REAL_ROM_PATH, [built], LAUNCH_KEY_SEQUENCE,
                work_directory=work_dir / "cemu", rom_label=ROM_LABEL,
                max_emulated_milliseconds=60_000, state_path=ARTIFICE_STATE_PATH,
            )
            entries = cemu_res["entries"]
            if entries.get("k6_mism", 1) != 0:
                metrics = {"combined_score": 0.0, "bit_exact": 0.0}
                artifacts = {"status": "mismatch", "k6_mism": str(entries.get("k6_mism"))}
            else:
                ticks = int(entries["k6_ticks"])
                score = float(SEED_MEDIAN_TICKS) / float(max(1, ticks))
                metrics = {"combined_score": score, "bit_exact": 1.0, "median_ticks": float(ticks)}
                artifacts = {"status": "bit_exact_accepted", "median_ticks": str(ticks), "speedup": f"{score:.4f}x"}
        except (CemuRunError, KeyError, OSError) as err:
            metrics = {"combined_score": 0.0, "bit_exact": 0.0}
            artifacts = {"status": "cemu_failed", "error": str(err)}

    cache_path.write_text(json.dumps({"metrics": metrics, "artifacts": artifacts}, indent=2), encoding="utf-8")
    if EvaluationResult is not None:
        return EvaluationResult(metrics=metrics, artifacts=artifacts)
    return {**metrics, **artifacts}


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "initial_program.c"
    res = evaluate(target)
    print(json.dumps({"metrics": res.metrics, "artifacts": res.artifacts} if hasattr(res, "metrics") else res, indent=2))

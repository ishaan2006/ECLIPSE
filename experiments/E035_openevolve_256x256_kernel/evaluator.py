"""E035 / Stage 3 256x256 ternary matmul OpenEvolve evaluator in headless CEmu.

Target ROM: eclipse_private/calculator.rom (TI-84 Plus CE Python, OS 5.8.2.0029, ASIC revision M, serial flash + cache)
Boot state: eclipse_private/cemu_state_headless_artifice.ce (arTIfiCE v2.1 installed)
Label: [CEmu-ti84ce-os5.8.2]
"""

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
EXPERIMENT_BUILD_ROOT = REPOSITORY_ROOT / "build/E035_openevolve_256x256_kernel"
CANDIDATE_WORK_ROOT = EXPERIMENT_BUILD_ROOT / "candidates"
CANDIDATE_METRICS_LOG_PATH = EXPERIMENT_BUILD_ROOT / "candidate_metrics.jsonl"

APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/E035_appvars"
REAL_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
ARTIFICE_STATE_PATH = REPOSITORY_ROOT / "eclipse_private/cemu_state_headless_artifice.ce"
CEDEV_BIN_DIRECTORY = REPOSITORY_ROOT / "CEdev/bin"

LAUNCH_KEY_SEQUENCE = "prgm,delay:300,enter,delay:300,enter,delay:1500,enter"
SEED_MEDIAN_TICKS = 5551  # Measured seed on OS 5.8.2 Python ROM [CEmu-ti84ce-os5.8.2]
SUSPICIOUS_IMPROVEMENT_FACTOR = 10.0
EMULATED_MILLISECOND_BUDGET = 120_000
ROM_LABEL = "CEmu-ti84ce-os5.8.2"

COPY_IGNORE_PATTERNS = ("bin", "bin_device", "obj*", "__pycache__")


class CandidateBuildError(RuntimeError):
    pass


def compute_sha256_of_file(file_path: Path) -> str:
    return hashlib.sha256(Path(file_path).read_bytes()).hexdigest()


def build_candidate_program(candidate_c_path: Path, candidate_work_directory: Path) -> tuple[Path, int]:
    """Copy stage3_kernel_bakeoff + dependencies, replace src/main.c, and build S3KERN.8xp."""
    candidate_c_path = Path(candidate_c_path)
    if not candidate_c_path.is_file():
        raise FileNotFoundError(f"candidate C source not found: {candidate_c_path}")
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
        error_output = (build_result.stderr + "\n" + build_result.stdout).strip()
        raise CandidateBuildError(error_output[-2500:])
    return built_program_path, built_program_path.stat().st_size


def run_candidate_in_cemu(program_path: Path, cemu_work_directory: Path) -> dict:
    appvar_paths = sorted(APPVAR_DIRECTORY.glob("*.8xv"))
    return run_calculator_program_in_cemu(
        REAL_ROM_PATH,
        [program_path],
        LAUNCH_KEY_SEQUENCE,
        work_directory=cemu_work_directory,
        rom_label=ROM_LABEL,
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=appvar_paths,
        state_path=ARTIFICE_STATE_PATH,
    )


def score_candidate_run(cemu_result: dict, binary_bytes: int = 0) -> tuple[dict, dict]:
    if cemu_result.get("run_status") != "COMPLETE":
        reason = f"run_status={cemu_result.get('run_status')} fatal={cemu_result.get('fatal_message', '')}"
        return (
            {"combined_score": 0.0, "bit_exact": 0.0},
            {"status": "incomplete_run", "reason": reason},
        )
    entries = cemu_result["entries"]
    if entries.get("kern_mism", 1) != 0:
        return (
            {"combined_score": 0.0, "bit_exact": 0.0},
            {"status": "bit_mismatch", "reason": f"kern_mism={entries.get('kern_mism')}"},
        )
    median_ticks = int(entries["kern_ticks"])
    min_ticks = int(entries["kern_min"])
    max_ticks = int(entries["kern_max"])
    score = float(SEED_MEDIAN_TICKS) / float(max(1, median_ticks))
    metrics = {
        "combined_score": score,
        "bit_exact": 1.0,
        "median_ticks": float(median_ticks),
        "ticks_saved": float(SEED_MEDIAN_TICKS - median_ticks),
    }
    artifacts = {
        "status": "bit_exact_accepted",
        "rom_label": ROM_LABEL,
        "median_ticks": str(median_ticks),
        "min_ticks": str(min_ticks),
        "max_ticks": str(max_ticks),
        "seed_ticks": str(SEED_MEDIAN_TICKS),
        "speedup_ratio": f"{score:.4f}x",
        "binary_bytes": str(binary_bytes),
    }
    if score > SUSPICIOUS_IMPROVEMENT_FACTOR:
        artifacts["warning"] = "suspicious_improvement_verify_no_cheating"
    return metrics, artifacts


def record_candidate_metrics(candidate_digest: str, candidate_path: Path, metrics: dict, artifacts: dict) -> None:
    CANDIDATE_METRICS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {"candidate_digest": candidate_digest, "metrics": metrics, "artifacts": artifacts}
    with CANDIDATE_METRICS_LOG_PATH.open("a", encoding="utf-8") as metrics_log_file:
        metrics_log_file.write(json.dumps(record, default=str) + "\n")
    if metrics.get("bit_exact") == 1.0:
        accepted_dir = EXPERIMENT_BUILD_ROOT / "accepted_candidates"
        accepted_dir.mkdir(parents=True, exist_ok=True)
        ticks = int(metrics["median_ticks"])
        shutil.copyfile(candidate_path, accepted_dir / f"ticks_{ticks}_{candidate_digest}.c")


def evaluate(program_path: str | Path):
    candidate_path = Path(program_path)
    candidate_digest = compute_sha256_of_file(candidate_path)[:16]
    candidate_work_directory = CANDIDATE_WORK_ROOT / candidate_digest
    cache_path = candidate_work_directory / "eval_cache.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        metrics, artifacts = cached["metrics"], cached["artifacts"]
        if EvaluationResult is not None:
            return EvaluationResult(metrics=metrics, artifacts=artifacts)
        return {**metrics, **artifacts}
    try:
        built_program_path, binary_bytes = build_candidate_program(candidate_path, candidate_work_directory)
    except CandidateBuildError as build_error:
        metrics = {"combined_score": 0.0, "bit_exact": 0.0}
        artifacts = {"status": "build_failed", "compiler_error": str(build_error)}
    except (OSError, ValueError, RuntimeError) as unexpected_error:
        metrics = {"combined_score": 0.0, "bit_exact": 0.0}
        artifacts = {"status": "build_exception", "error": str(unexpected_error)}
    else:
        try:
            cemu_result = run_candidate_in_cemu(built_program_path, candidate_work_directory / "cemu")
            metrics, artifacts = score_candidate_run(cemu_result, binary_bytes=binary_bytes)
        except CemuRunError as cemu_error:
            metrics = {"combined_score": 0.0, "bit_exact": 0.0}
            artifacts = {"status": "cemu_timeout_or_crash", "cemu_error": str(cemu_error)}
        except (OSError, ValueError, RuntimeError, KeyError) as unexpected_error:
            metrics = {"combined_score": 0.0, "bit_exact": 0.0}
            artifacts = {"status": "cemu_exception", "error": str(unexpected_error)}

    candidate_work_directory.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"metrics": metrics, "artifacts": artifacts}, indent=2), encoding="utf-8")
    record_candidate_metrics(candidate_digest, candidate_path, metrics, artifacts)
    if EvaluationResult is not None:
        return EvaluationResult(metrics=metrics, artifacts=artifacts)
    return {**metrics, **artifacts}


def main(argument_list=None) -> int:
    import argparse

    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument(
        "--candidate",
        type=Path,
        default=Path(__file__).resolve().parent / "initial_program.c",
    )
    arguments = argument_parser.parse_args(argument_list)
    result = evaluate(arguments.candidate)
    output = {"metrics": result.metrics, "artifacts": result.artifacts} if hasattr(result, "metrics") else result
    print(json.dumps(output, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""N02 evaluator: build candidate eZ80 MLT dot-product assembly and measure cycles + 1000-image bit-exactness in CEmu.

Target ROM: eclipse_private/calculator.rom (TI-84 Plus CE Python, OS 5.8.2.0029, ASIC revision M, serial flash + cache)
Boot state: eclipse_private/cemu_state_headless_artifice.ce (arTIfiCE v2.1 installed)
Label: [CEmu-ti84ce-os5.8.2]
Seed baseline: 2,859,950 median cycles per inference, 0 mismatches on 1000 images, logits_fnv1a32 = 1676068399.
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

CALC_PROGRAM_DIRECTORY = REPOSITORY_ROOT / "calc/infer_mnist_int8_mlp"
COMMON_LIBRARY_DIRECTORY = REPOSITORY_ROOT / "calc/eclipse_common"
SEED_KERNEL_ASSEMBLY_PATH = CALC_PROGRAM_DIRECTORY / "asm/dot_row_mlt.s"
EXPERIMENT_BUILD_ROOT = REPOSITORY_ROOT / "build/N02_openevolve_mlt_kernel"
CANDIDATE_WORK_ROOT = EXPERIMENT_BUILD_ROOT / "candidates"
CANDIDATE_METRICS_LOG_PATH = EXPERIMENT_BUILD_ROOT / "candidate_metrics.jsonl"

APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P2-T04"
MANIFEST_PATH = APPVAR_DIRECTORY / "manifest.json"
REAL_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
ARTIFICE_STATE_PATH = REPOSITORY_ROOT / "eclipse_private/cemu_state_headless_artifice.ce"
CEDEV_BIN_DIRECTORY = REPOSITORY_ROOT / "CEdev/bin"

# Launch arTIfiCE (program A in prgm menu), wait for shell, then press enter to launch MLPMINF (the only ASM program).
LAUNCH_MLP_PROGRAM_VIA_ARTIFICE_KEY_SEQUENCE = "prgm,delay:300,enter,delay:300,enter,delay:1500,enter"

SEED_MEDIAN_CYCLES_PER_INFERENCE = 2859950  # Measured seed on OS 5.8.2 Python ROM [CEmu-ti84ce-os5.8.2]
SUSPICIOUS_IMPROVEMENT_FACTOR = 4.0
EMULATED_MILLISECOND_BUDGET = 150_000
ROM_LABEL = "CEmu-ti84ce-os5.8.2"

COPY_IGNORE_PATTERNS = ("bin", "bin_device", "obj*", "__pycache__")


class CandidateBuildError(RuntimeError):
    pass


def compute_sha256_of_file(file_path: Path) -> str:
    return hashlib.sha256(Path(file_path).read_bytes()).hexdigest()


def build_candidate_program(candidate_assembly_path: Path, candidate_work_directory: Path) -> tuple[Path, int]:
    """Copy the calc tree, place candidate assembly at asm/dot_row_mlt.s, and build MLPMINF.8xp.

    Returns (built_program_path, object_file_size_bytes).
    """
    candidate_assembly_path = Path(candidate_assembly_path)
    if not candidate_assembly_path.is_file():
        raise FileNotFoundError(f"candidate assembly not found: {candidate_assembly_path}")
    if candidate_work_directory.exists():
        shutil.rmtree(candidate_work_directory)
    candidate_calc_directory = candidate_work_directory / "calc"
    shutil.copytree(
        CALC_PROGRAM_DIRECTORY,
        candidate_calc_directory / "infer_mnist_int8_mlp",
        ignore=shutil.ignore_patterns(*COPY_IGNORE_PATTERNS),
    )
    shutil.copytree(
        COMMON_LIBRARY_DIRECTORY,
        candidate_calc_directory / "eclipse_common",
        ignore=shutil.ignore_patterns(*COPY_IGNORE_PATTERNS),
    )
    program_directory = candidate_calc_directory / "infer_mnist_int8_mlp"
    source_text = candidate_assembly_path.read_text(encoding="utf-8")
    if not source_text.endswith("\n"):
        source_text += "\n"
    (program_directory / "asm/dot_row_mlt.s").write_text(source_text, encoding="utf-8")

    build_environment = dict(os.environ)
    build_environment["PATH"] = f"{CEDEV_BIN_DIRECTORY}:{build_environment.get('PATH', '')}"
    build_result = subprocess.run(
        ["make", "-C", str(program_directory), "MLP_VARIANT=mlt"],
        env=build_environment,
        capture_output=True,
        text=True,
        check=False,
    )
    built_program_path = program_directory / "bin/MLPMINF.8xp"
    if build_result.returncode != 0 or not built_program_path.is_file():
        error_output = (build_result.stderr + "\n" + build_result.stdout).strip()
        raise CandidateBuildError(error_output[-2500:])
    asm_obj_path = program_directory / "obj_mlt/asm/dot_row_mlt.s.o"
    obj_bytes = asm_obj_path.stat().st_size if asm_obj_path.is_file() else 0
    return built_program_path, obj_bytes


def run_candidate_on_1000_images_in_cemu(program_path: Path, cemu_work_directory: Path) -> dict:
    appvar_paths = sorted(APPVAR_DIRECTORY.glob("*.8xv"))
    return run_calculator_program_in_cemu(
        REAL_ROM_PATH,
        [program_path],
        LAUNCH_MLP_PROGRAM_VIA_ARTIFICE_KEY_SEQUENCE,
        work_directory=cemu_work_directory,
        rom_label=ROM_LABEL,
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=appvar_paths,
        state_path=ARTIFICE_STATE_PATH,
    )


def score_candidate_run(cemu_result: dict, obj_bytes: int = 0) -> tuple[dict, dict]:
    """Turn one CEmu result into (metrics_dict, artifacts_dict). Pure function."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if cemu_result.get("run_status") != "COMPLETE":
        reason = f"run_status={cemu_result.get('run_status')} fatal={cemu_result.get('fatal_message', '')}"
        return (
            {"combined_score": 0.0, "bit_exact": 0.0},
            {"status": "incomplete_run", "reason": reason},
        )
    entries = cemu_result["entries"]
    if entries.get("golden100_mism", 1) != 0 or entries.get("all1000_mism", 1) != 0:
        reason = (
            f"Bit-exactness check failed: golden100_mism={entries.get('golden100_mism')}, "
            f"all1000_mism={entries.get('all1000_mism')}, first_mism_idx={entries.get('first_mism_idx')}, "
            f"correct_1000={entries.get('correct_1000')} (expected 977)."
        )
        return (
            {"combined_score": 0.0, "bit_exact": 0.0},
            {"status": "bit_mismatch", "reason": reason, "entries": json.dumps(entries)},
        )
    expected_hash = manifest["host_fnv1a_32_of_all_logits_bytes"]
    if entries.get("logits_fnv1a32") != expected_hash:
        reason = f"logits_fnv1a32={entries.get('logits_fnv1a32')} != expected {expected_hash}"
        return (
            {"combined_score": 0.0, "bit_exact": 0.0},
            {"status": "hash_mismatch", "reason": reason},
        )
    median_cycles = int(entries["mlp_inf1_med"])
    min_cycles = int(entries["mlp_inf1_min"])
    max_cycles = int(entries["mlp_inf1_max"])
    score = float(SEED_MEDIAN_CYCLES_PER_INFERENCE) / float(median_cycles)
    cycles_saved = SEED_MEDIAN_CYCLES_PER_INFERENCE - median_cycles
    metrics = {
        "combined_score": score,
        "bit_exact": 1.0,
        "median_cycles": float(median_cycles),
        "cycles_saved": float(cycles_saved),
    }
    artifacts = {
        "status": "bit_exact_accepted",
        "rom_label": ROM_LABEL,
        "median_cycles": str(median_cycles),
        "min_cycles": str(min_cycles),
        "max_cycles": str(max_cycles),
        "seed_cycles": str(SEED_MEDIAN_CYCLES_PER_INFERENCE),
        "cycles_saved_vs_seed": str(cycles_saved),
        "speedup_ratio": f"{score:.6f}x",
        "obj_size_bytes": str(obj_bytes),
    }
    if score > SUSPICIOUS_IMPROVEMENT_FACTOR:
        artifacts["warning"] = "suspicious_more_than_four_times_seed"
    return metrics, artifacts


def record_candidate_metrics(candidate_digest: str, candidate_path: Path, metrics: dict, artifacts: dict) -> None:
    CANDIDATE_METRICS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "candidate_digest": candidate_digest,
        "metrics": metrics,
        "artifacts": artifacts,
    }
    with CANDIDATE_METRICS_LOG_PATH.open("a", encoding="utf-8") as metrics_log_file:
        metrics_log_file.write(json.dumps(record, default=str) + "\n")
    if metrics.get("bit_exact") == 1.0:
        accepted_dir = EXPERIMENT_BUILD_ROOT / "accepted_candidates"
        accepted_dir.mkdir(parents=True, exist_ok=True)
        cycles = int(metrics["median_cycles"])
        shutil.copyfile(candidate_path, accepted_dir / f"cycles_{cycles}_{candidate_digest}.s")


def evaluate(program_path: str | Path):
    """OpenEvolve evaluator contract: program_path is a candidate .s file."""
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
        built_program_path, obj_bytes = build_candidate_program(candidate_path, candidate_work_directory)
    except CandidateBuildError as build_error:
        metrics = {"combined_score": 0.0, "bit_exact": 0.0}
        artifacts = {
            "status": "build_failed",
            "assembler_error": str(build_error),
        }
    except (OSError, ValueError, RuntimeError) as unexpected_error:
        metrics = {"combined_score": 0.0, "bit_exact": 0.0}
        artifacts = {
            "status": "build_exception",
            "error": str(unexpected_error),
        }
    else:
        try:
            cemu_result = run_candidate_on_1000_images_in_cemu(built_program_path, candidate_work_directory / "cemu")
            metrics, artifacts = score_candidate_run(cemu_result, obj_bytes=obj_bytes)
        except CemuRunError as cemu_error:
            metrics = {"combined_score": 0.0, "bit_exact": 0.0}
            artifacts = {
                "status": "cemu_timeout_or_crash",
                "cemu_error": str(cemu_error),
            }
        except (OSError, ValueError, RuntimeError, KeyError) as unexpected_error:
            metrics = {"combined_score": 0.0, "bit_exact": 0.0}
            artifacts = {
                "status": "cemu_exception",
                "error": str(unexpected_error),
            }

    candidate_work_directory.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"metrics": metrics, "artifacts": artifacts}, indent=2), encoding="utf-8")
    record_candidate_metrics(candidate_digest, candidate_path, metrics, artifacts)
    if EvaluationResult is not None:
        return EvaluationResult(metrics=metrics, artifacts=artifacts)
    return {**metrics, **artifacts}


def main(argument_list=None) -> int:
    import argparse

    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--candidate", type=Path, default=SEED_KERNEL_ASSEMBLY_PATH)
    arguments = argument_parser.parse_args(argument_list)
    result = evaluate(arguments.candidate)
    if hasattr(result, "metrics"):
        output = {"metrics": result.metrics, "artifacts": result.artifacts}
    else:
        output = result
    print(json.dumps(output, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""E006 rung 4 (P4-T03.2): evaluator for a candidate MLT dot-product kernel, run in headless CEmu.

The candidate is a complete eZ80 assembly file with the same entry point and calling convention as
calc/infer_mnist_int8_mlp/asm/dot_row_mlt.s (`_dot_row_mlt_sum`). Each candidate is built in its own copy of the
calc tree under build/P4-T03.2/candidates/, so the official MLPMINF build in calc/ is never touched.

Acceptance rule (manual 4.3 and 6): a candidate counts only if it is bit-exact on all 1000 test images
(`all1000_mism == 0`, every image's logits equal the host integer reference, plus `logits_fnv1a32` equal to the
manifest). Anything else gets combined_score 0.0 and a reason string.

Fitness: combined_score = seed_median_cycles / candidate_median_cycles, so the seed scores 1.0 and higher is better.
A score more than 3x the seed is flagged `suspicious_more_than_three_times_seed` (manual 4.3) and must be
explained before it is trusted.

Labels: all numbers are [CEmu-standin-rom]. Device numbers are not produced here.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT))

from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

CALC_PROGRAM_DIRECTORY = REPOSITORY_ROOT / "calc/infer_mnist_int8_mlp"
COMMON_LIBRARY_DIRECTORY = REPOSITORY_ROOT / "calc/eclipse_common"
SEED_KERNEL_ASSEMBLY_PATH = CALC_PROGRAM_DIRECTORY / "asm/dot_row_mlt.s"
CANDIDATE_WORK_ROOT = REPOSITORY_ROOT / "build/P4-T03.2/candidates"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P2-T04"
MANIFEST_PATH = APPVAR_DIRECTORY / "manifest.json"
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
CEDEV_BIN_DIRECTORY = REPOSITORY_ROOT / "CEdev/bin"
LAUNCH_MLP_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
SEED_MEDIAN_CYCLES_PER_INFERENCE = 2961364  # E006 rung 3, [CEmu-standin-rom]
SUSPICIOUS_IMPROVEMENT_FACTOR = 3.0
EMULATED_MILLISECOND_BUDGET = 600_000
ROM_LABEL = "CEmu-standin-rom"
CANDIDATE_METRICS_LOG_PATH = REPOSITORY_ROOT / "build/P4-T03.3/candidate_metrics.jsonl"

COPY_IGNORE_PATTERNS = ("bin", "bin_device", "obj*", "__pycache__")


class CandidateBuildError(RuntimeError):
    pass


def compute_sha256_of_file(file_path):
    return hashlib.sha256(Path(file_path).read_bytes()).hexdigest()


def build_candidate_program(candidate_assembly_path, candidate_work_directory):
    """Copy the calc tree, put the candidate kernel in asm/, and build MLPMINF. Returns the .8xp path."""
    candidate_assembly_path = Path(candidate_assembly_path)
    if not candidate_assembly_path.is_file():
        raise FileNotFoundError(f"candidate assembly not found: {candidate_assembly_path}")
    if candidate_work_directory.exists():
        shutil.rmtree(candidate_work_directory)
    candidate_calc_directory = candidate_work_directory / "calc"
    shutil.copytree(CALC_PROGRAM_DIRECTORY, candidate_calc_directory / "infer_mnist_int8_mlp",
                    ignore=shutil.ignore_patterns(*COPY_IGNORE_PATTERNS))
    shutil.copytree(COMMON_LIBRARY_DIRECTORY, candidate_calc_directory / "eclipse_common",
                    ignore=shutil.ignore_patterns(*COPY_IGNORE_PATTERNS))
    program_directory = candidate_calc_directory / "infer_mnist_int8_mlp"
    shutil.copyfile(candidate_assembly_path, program_directory / "asm/dot_row_mlt.s")
    build_environment = dict(os.environ)
    build_environment["PATH"] = f"{CEDEV_BIN_DIRECTORY}:{build_environment['PATH']}"
    build_result = subprocess.run(
        ["make", "-C", str(program_directory), "MLP_VARIANT=mlt"],
        env=build_environment, capture_output=True, text=True, check=False,
    )
    built_program_path = program_directory / "bin/MLPMINF.8xp"
    if build_result.returncode != 0 or not built_program_path.is_file():
        raise CandidateBuildError(build_result.stderr[-2000:] or build_result.stdout[-2000:])
    return built_program_path


def run_candidate_on_1000_images_in_cemu(program_path, cemu_work_directory):
    appvar_paths = sorted(APPVAR_DIRECTORY.glob("*.8xv"))
    return run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [program_path],
        LAUNCH_MLP_PROGRAM_KEY_SEQUENCE,
        work_directory=cemu_work_directory,
        rom_label=ROM_LABEL,
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=appvar_paths,
    )


def score_candidate_run(cemu_result):
    """Turn one CEmu result into the OpenEvolve metric dict. Pure function, unit-testable."""
    manifest = json.loads(MANIFEST_PATH.read_text())
    if cemu_result.get("run_status") != "COMPLETE":
        return {"combined_score": 0.0, "bit_exact": False, "reason": f"run_status {cemu_result.get('run_status')}"}
    entries = cemu_result["entries"]
    if entries["golden100_mism"] != 0 or entries["all1000_mism"] != 0:
        return {"combined_score": 0.0, "bit_exact": False,
                "reason": f"mismatch golden100={entries['golden100_mism']} all1000={entries['all1000_mism']}"}
    if entries["logits_fnv1a32"] != manifest["host_fnv1a_32_of_all_logits_bytes"]:
        return {"combined_score": 0.0, "bit_exact": False, "reason": "logits hash differs from manifest"}
    median_cycles = entries["mlp_inf1_med"]
    score = SEED_MEDIAN_CYCLES_PER_INFERENCE / median_cycles
    metrics = {
        "combined_score": score,
        "bit_exact": True,
        "median_cycles_per_inference_ctemu": median_cycles,
        "reason": "bit-exact on 1000 images",
    }
    if score > SUSPICIOUS_IMPROVEMENT_FACTOR:
        metrics["suspicious_more_than_three_times_seed"] = True
    return metrics


def record_candidate_metrics(candidate_digest, metrics):
    CANDIDATE_METRICS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CANDIDATE_METRICS_LOG_PATH.open("a") as metrics_log_file:
        metrics_log_file.write(json.dumps({"candidate_digest": candidate_digest, **metrics}, default=str) + "\n")


def evaluate(program_path):
    """OpenEvolve evaluator contract: program_path is a candidate .s file; returns a dict of metrics."""
    candidate_path = Path(program_path)
    candidate_digest = compute_sha256_of_file(candidate_path)[:16]
    candidate_work_directory = CANDIDATE_WORK_ROOT / candidate_digest
    try:
        built_program_path = build_candidate_program(candidate_path, candidate_work_directory)
    except CandidateBuildError as build_error:
        metrics = {"combined_score": 0.0, "bit_exact": False, "reason": f"build failed: {build_error}"}
    else:
        cemu_result = run_candidate_on_1000_images_in_cemu(built_program_path, candidate_work_directory / "cemu")
        metrics = score_candidate_run(cemu_result)
    record_candidate_metrics(candidate_digest, metrics)
    return metrics


def main(argument_list=None):
    import argparse

    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--candidate", type=Path, default=SEED_KERNEL_ASSEMBLY_PATH)
    arguments = argument_parser.parse_args(argument_list)
    print(json.dumps(evaluate(arguments.candidate), indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""P4-T10.2 and P4-T10.3: build one layer-kernel variant and run all 14 layer shapes in CEmu (stand-in ROM).

Usage (from the repository root, CEdev/bin on PATH, eclipse_private/calculator.rom present):
  .venv/bin/python experiments/E010_cost_based_kernel_selection/source/run_layer_kernel_ladder_in_cemu.py plain
  .venv/bin/python experiments/E010_cost_based_kernel_selection/source/run_layer_kernel_ladder_in_cemu.py mlt --negative-control

Variants: plain (program LAYPLAIN, archive LKW), zero_point (LAYZERO, LKZ), mlt (LAYMLT, LKZ).
Writes experiments/E010_cost_based_kernel_selection/raw/<variant>[_negative_control].json (raw run output: entries
kNN_med/min/max/fnv, ovh_cycles, shape_mism) and returns the path. Labels: CEmu-standin-rom.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT))

from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

EXPERIMENT_DIRECTORY = Path(__file__).resolve().parents[1]
PROGRAM_SOURCE_DIRECTORY = REPOSITORY_ROOT / "calc/bench_layer_kernel_ladder"
LAYER_SHAPE_BUILD_DIRECTORY = REPOSITORY_ROOT / "build/P4-T10"
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 1_800_000
VARIANT_PROGRAM_NAME = {"plain": "LAYPLAIN", "zero_point": "LAYZERO", "mlt": "LAYMLT"}
VARIANT_ARCHIVE_NAME = {"plain": "LKW", "zero_point": "LKZ", "mlt": "LKZ"}


def build_program_for_variant(variant: str, negative_control: bool, output_directory: Path) -> Path:
    if variant not in VARIANT_PROGRAM_NAME:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(VARIANT_PROGRAM_NAME)}")
    program_name = VARIANT_PROGRAM_NAME[variant]
    object_directory_name = {"plain": "obj_plain", "zero_point": "obj_zero_point", "mlt": "obj_mlt"}[variant]
    # The makefile does not track flag changes: remove the objects before every build (lesson from earlier passes).
    shutil.rmtree(PROGRAM_SOURCE_DIRECTORY / object_directory_name, ignore_errors=True)
    # The CEdev 'build' target only checks bin/<NAME>.8xp, so the old program must go too (E009 lesson).
    for stale_output in (PROGRAM_SOURCE_DIRECTORY / "bin").glob(f"{VARIANT_PROGRAM_NAME[variant]}.*"):
        stale_output.unlink()
    make_arguments = ["make", "-C", str(PROGRAM_SOURCE_DIRECTORY), f"LAYER_VARIANT={variant}",
                      f"LAYER_SHAPE_BUILD_DIR={LAYER_SHAPE_BUILD_DIRECTORY}"]
    if negative_control:
        make_arguments.append("LAYER_NEGATIVE_CONTROL=1")
    subprocess.run(make_arguments, check=True, stdout=subprocess.DEVNULL)
    output_directory.mkdir(parents=True, exist_ok=True)
    built_program = PROGRAM_SOURCE_DIRECTORY / f"bin/{program_name}.8xp"
    copied_program = output_directory / f"{program_name}.8xp"
    shutil.copy(built_program, copied_program)
    return copied_program


def run_variant_in_cemu(variant: str, negative_control: bool) -> Path:
    suffix = "_negative_control" if negative_control else ""
    run_directory = LAYER_SHAPE_BUILD_DIRECTORY / f"{variant}{suffix}"
    program_path = build_program_for_variant(variant, negative_control, run_directory)
    archive_path = LAYER_SHAPE_BUILD_DIRECTORY / f"{VARIANT_ARCHIVE_NAME[variant]}.8xv"
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [program_path],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=run_directory / "cemu_run",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=[archive_path],
    )
    if result.get("run_status") != "COMPLETE":
        raise RuntimeError(f"{variant}{suffix} did not complete: {result}")
    raw_directory = EXPERIMENT_DIRECTORY / "raw"
    raw_directory.mkdir(exist_ok=True)
    raw_path = raw_directory / f"{variant}{suffix}.json"
    raw_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return raw_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("variant", choices=sorted(VARIANT_PROGRAM_NAME))
    parser.add_argument("--negative-control", action="store_true", help="flip one accumulator bit (must be rejected)")
    arguments = parser.parse_args()
    raw_path = run_variant_in_cemu(arguments.variant, arguments.negative_control)
    print(f"wrote {raw_path}")


if __name__ == "__main__":
    main()

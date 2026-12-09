"""E009: build COMPMLP once per held-out network (its generated header), run it in CEmu, and save one JSON per network.

Each run uses the stand-in ROM (label CEmu-standin-rom). The calculator program checks every golden logit (bit-exact)
and records the inference timing as cmp_inf1_* (31-sample median, overhead subtracted).
Build folders: build/E009/<network>/ (made by make_held_out_networks_and_golden_vectors.py).
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT))

from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

PROGRAM_SOURCE_DIRECTORY = REPOSITORY_ROOT / "calc/eclipse_compiled_dense_int8"
NETWORK_ROOT = REPOSITORY_ROOT / "build/E009"
TEST_VECTOR_DIRECTORY = REPOSITORY_ROOT / "build/P2-T04"
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
RAW_RESULTS_DIRECTORY = REPOSITORY_ROOT / "experiments/E009_cost_model_accuracy/raw"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 900_000
SHARED_TEST_VECTOR_APPVAR_NAMES = ["MLPI1", "MLPI2", "MLPI3", "MLPI4", "MLPLBL"]
NETWORK_NAMES = ["h1_256_16_10", "h2_256_32_10", "h3_256_40_40_10", "h4_256_48_24_10", "h5_256_64_32_10"]


def build_compiled_program_for_network(network_name: str) -> Path:
    network_build_directory = NETWORK_ROOT / network_name
    for stale_directory in ("obj", "bin"):
        shutil.rmtree(PROGRAM_SOURCE_DIRECTORY / stale_directory, ignore_errors=True)
    environment = dict(os.environ)
    environment["PATH"] = f"{REPOSITORY_ROOT / 'CEdev/bin'}{os.pathsep}{environment['PATH']}"
    subprocess.run(["make", "-C", str(PROGRAM_SOURCE_DIRECTORY),
                    f"ECLIPSE_MODEL_BUILD_DIR={network_build_directory}"], check=True, env=environment,
                   stdout=subprocess.DEVNULL)
    built_program = PROGRAM_SOURCE_DIRECTORY / "bin/COMPMLP.8xp"
    copied_program = network_build_directory / "COMPMLP.8xp"
    shutil.copy(built_program, copied_program)
    return copied_program


def run_network_in_cemu(network_name: str, program_path: Path) -> dict:
    network_build_directory = NETWORK_ROOT / network_name
    archive_paths = [network_build_directory / "ECLWGT.8xv", network_build_directory / "MLPGOU.8xv"] + [
        TEST_VECTOR_DIRECTORY / f"{name}.8xv" for name in SHARED_TEST_VECTOR_APPVAR_NAMES]
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH,
        [program_path],
        LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=network_build_directory / "cemu_run",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=archive_paths,
    )
    return result


def main() -> None:
    RAW_RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for network_name in NETWORK_NAMES:
        program_path = build_compiled_program_for_network(network_name)
        result = run_network_in_cemu(network_name, program_path)
        (RAW_RESULTS_DIRECTORY / f"{network_name}.json").write_text(json.dumps(result, indent=1) + "\n")
        entries = result.get("entries", {})
        print(network_name, result.get("run_status"), {key: entries.get(key) for key in (
            "golden100_mism", "all1000_mism", "correct_1000", "cmp_inf1_med", "cmp_inf1_min", "cmp_inf1_max")})


if __name__ == "__main__":
    main()

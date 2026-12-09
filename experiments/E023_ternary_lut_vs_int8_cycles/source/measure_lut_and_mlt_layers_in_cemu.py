"""P6-T02.4: measure the ternary LUT layer (S2LUTOP) and the INT8 zero-point MLT layer (ZPMLT) in headless CEmu.

Both programs run the same 256 -> 640 layer (build/P6-T02.1 and build/P5-T01.3.2 hold the same codes and activations).
Each program reports 1 warm-up and 31 timed runs of the whole layer with the 32 kHz tick timer. This script writes
experiments/E023_ternary_lut_vs_int8_cycles/results.csv (ticks, correctness) and raw/ JSON per program.

Labels: CEmu-standin-rom. Run from the repository root with .venv active:
    .venv/bin/python experiments/E023_ternary_lut_vs_int8_cycles/source/measure_lut_and_mlt_layers_in_cemu.py
"""

import csv
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIRECTORY = REPOSITORY_ROOT / "experiments/E023_ternary_lut_vs_int8_cycles"
RAW_DIRECTORY = EXPERIMENT_DIRECTORY / "raw"
RESULTS_CSV_PATH = EXPERIMENT_DIRECTORY / "results.csv"
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 900_000
ROM_LABEL = "CEmu-standin-rom"
TIMING_REPETITIONS = 31
CSV_COLUMNS = ["experiment_id", "variant_name", "metric_name", "metric_unit", "value", "measurement_source",
               "repetitions", "median", "min", "max", "iqr", "git_commit", "timestamp_utc"]

PROGRAMS = {
    "ternary_lut_s2lutop": {
        "program": REPOSITORY_ROOT / "calc/infer_stage2_ternary_ops/bin/S2LUTOP.8xp",
        "appvar_directory": REPOSITORY_ROOT / "build/P5-T01.3.2",
        "mismatch_entry": "lut_mism",
    },
    "int8_zero_point_mlt_zpmlt": {
        "program": REPOSITORY_ROOT / "calc/infer_zero_point_mlt_layer/bin/ZPMLT.8xp",
        "appvar_directory": REPOSITORY_ROOT / "build/P6-T02.1",
        "mismatch_entry": "zpm_mism",
    },
}


def _git_commit_short() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPOSITORY_ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def _measure_program(variant_name: str, configuration: dict) -> dict:
    raw_path = RAW_DIRECTORY / f"{variant_name}.json"
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH, [configuration["program"]], LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=REPOSITORY_ROOT / "build/E023" / variant_name, rom_label=ROM_LABEL,
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=sorted(configuration["appvar_directory"].glob("*.8xv")),
    )
    raw_path.write_text(json.dumps(result, indent=2) + "\n")
    if result["run_status"] != "COMPLETE":
        raise RuntimeError(f"{variant_name} did not complete: {result}")
    if result["entries"]["timing_reps"] != TIMING_REPETITIONS:
        raise ValueError(f"{variant_name} reported {result['entries']['timing_reps']} repetitions")
    return result


def main() -> None:
    RAW_DIRECTORY.mkdir(parents=True, exist_ok=True)
    git_commit = _git_commit_short()
    timestamp_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for variant_name, configuration in PROGRAMS.items():
        result = _measure_program(variant_name, configuration)
        entries = result["entries"]
        if entries[configuration["mismatch_entry"]] != 0:
            raise ValueError(f"{variant_name} mismatches the host expected output: {entries[configuration['mismatch_entry']]}")
        for statistic in ("min", "med", "max"):
            ticks = entries[f"tick_32k_{statistic}"]
            rows.append({"experiment_id": "E023", "variant_name": variant_name,
                         "metric_name": f"layer_{statistic}_ticks_32k", "metric_unit": "ticks_32k",
                         "value": ticks, "measurement_source": ROM_LABEL, "repetitions": TIMING_REPETITIONS,
                         "median": entries["tick_32k_med"] if statistic == "med" else "",
                         "min": entries["tick_32k_min"], "max": entries["tick_32k_max"], "iqr": "",
                         "git_commit": git_commit, "timestamp_utc": timestamp_utc})
        rows.append({"experiment_id": "E023", "variant_name": variant_name,
                     "metric_name": "mismatching_outputs_vs_host", "metric_unit": "count",
                     "value": entries[configuration["mismatch_entry"]], "measurement_source": ROM_LABEL,
                     "repetitions": 1, "median": "", "min": "", "max": "", "iqr": "",
                     "git_commit": git_commit, "timestamp_utc": timestamp_utc})
    with RESULTS_CSV_PATH.open("w", newline="") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(RESULTS_CSV_PATH)


if __name__ == "__main__":
    main()

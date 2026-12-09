"""P4-T11.2.1 and P4-T11.2.2: whole-layer timing of the ternary LUT layer (S2LUTOP) and the INT8 row-scale layer (I8ROWS), 256 -> 640,
in headless CEmu on the stand-in ROM. Both programs run from the same Q16 input and both must match their own host golden.

Rows are appended to experiments/E024_budget_constrained_kernel_choice/results.csv; raw JSON per program goes to raw/.
Labels: CEmu-standin-rom. Run from the repository root with .venv active:
    PYTHONPATH=$PWD .venv/bin/python experiments/E024_budget_constrained_kernel_choice/source/measure_lut_and_int8_row_scale_layers_in_cemu.py [pair|A|B|C ...]
(no argument = pair; "pair" is the 256 -> 640 layer of P4-T11.2.1; A, B, C are the shapes of P4-T11.2.2, which need
make_layer_shape_appvars.py and build_layer_shape_programs.sh first.)
DUPLICATE_OF: experiments/E023_ternary_lut_vs_int8_cycles/source/measure_lut_and_mlt_layers_in_cemu.py (same protocol)
"""

import csv
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIRECTORY = REPOSITORY_ROOT / "experiments/E024_budget_constrained_kernel_choice"
RAW_DIRECTORY = EXPERIMENT_DIRECTORY / "raw"
RESULTS_CSV_PATH = EXPERIMENT_DIRECTORY / "results.csv"
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 900_000
ROM_LABEL = "CEmu-standin-rom"
TIMING_REPETITIONS = 31
CSV_COLUMNS = ["experiment_id", "variant_name", "metric_name", "metric_unit", "value", "measurement_source",
               "repetitions", "median", "min", "max", "iqr", "git_commit", "timestamp_utc"]

SHAPE_LETTER_TO_LAYER_LABEL = {"A": "256x256", "B": "640x256", "C": "256x64"}


def _shape_programs(letter: str) -> dict:
    shape_directory = REPOSITORY_ROOT / "build/P4-T11.2.2" / letter
    return {
        f"ternary_lut_LUT{letter}_{SHAPE_LETTER_TO_LAYER_LABEL[letter]}": {
            "program": REPOSITORY_ROOT / f"calc/infer_stage2_ternary_ops/bin/LUT{letter}.8xp",
            "appvar_directory": shape_directory, "mismatch_entry": "lut_mism"},
        f"int8_row_scale_I8R{letter}_{SHAPE_LETTER_TO_LAYER_LABEL[letter]}": {
            "program": REPOSITORY_ROOT / f"calc/infer_int8_row_scale_layer/bin/I8R{letter}.8xp",
            "appvar_directory": shape_directory, "mismatch_entry": "i8r_mism"},
    }


PROGRAMS = {
    "ternary_lut_s2lutop_256x640": {
        "program": REPOSITORY_ROOT / "calc/infer_stage2_ternary_ops/bin/S2LUTOP.8xp",
        "appvar_directory": REPOSITORY_ROOT / "build/P5-T01.3.2",
        "mismatch_entry": "lut_mism",
    },
    "int8_row_scale_i8rows_256x640": {
        "program": REPOSITORY_ROOT / "calc/infer_int8_row_scale_layer/bin/I8ROWS.8xp",
        "appvar_directory": REPOSITORY_ROOT / "build/P4-T11.2.1/int8_row_scale",
        "mismatch_entry": "i8r_mism",
    },
}


def _selected_programs(selection: list[str]) -> dict:
    programs = {}
    for selection_item in selection:
        if selection_item == "pair":
            programs.update({name: config for name, config in PROGRAMS.items()})
        elif selection_item in SHAPE_LETTER_TO_LAYER_LABEL:
            programs.update(_shape_programs(selection_item))
        else:
            raise ValueError(f"unknown selection {selection_item!r}: use pair, A, B or C")
    return programs


def _git_commit_short() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPOSITORY_ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def _measure_program(variant_name: str, configuration: dict) -> dict:
    result = run_calculator_program_in_cemu(
        STAND_IN_ROM_PATH, [configuration["program"]], LAUNCH_PROGRAM_KEY_SEQUENCE,
        work_directory=REPOSITORY_ROOT / "build/E024_P4-T11.2.1" / variant_name, rom_label=ROM_LABEL,
        max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
        archive_files_to_send=sorted(configuration["appvar_directory"].glob("*.8xv")),
    )
    (RAW_DIRECTORY / f"{variant_name}.json").write_text(json.dumps(result, indent=2) + "\n")
    if result["run_status"] != "COMPLETE":
        raise RuntimeError(f"{variant_name} did not complete: {result}")
    if result["entries"]["timing_reps"] != TIMING_REPETITIONS:
        raise ValueError(f"{variant_name} reported {result['entries']['timing_reps']} repetitions")
    if result["entries"][configuration["mismatch_entry"]] != 0:
        raise ValueError(f"{variant_name} mismatches its golden: {result['entries'][configuration['mismatch_entry']]}")
    return result


def main(selection: list[str]) -> None:
    RAW_DIRECTORY.mkdir(parents=True, exist_ok=True)
    git_commit = _git_commit_short()
    timestamp_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for variant_name, configuration in _selected_programs(selection).items():
        entries = _measure_program(variant_name, configuration)["entries"]
        for statistic in ("min", "med", "max"):
            rows.append({"experiment_id": "E024", "variant_name": variant_name,
                         "metric_name": f"layer_{statistic}_ticks_32k", "metric_unit": "ticks_32k",
                         "value": entries[f"tick_32k_{statistic}"], "measurement_source": ROM_LABEL,
                         "repetitions": TIMING_REPETITIONS,
                         "median": entries["tick_32k_med"] if statistic == "med" else "",
                         "min": entries["tick_32k_min"], "max": entries["tick_32k_max"], "iqr": "",
                         "git_commit": git_commit, "timestamp_utc": timestamp_utc})
        rows.append({"experiment_id": "E024", "variant_name": variant_name,
                     "metric_name": "mismatching_outputs_vs_host", "metric_unit": "count",
                     "value": 0, "measurement_source": ROM_LABEL, "repetitions": 1, "median": "", "min": "",
                     "max": "", "iqr": "", "git_commit": git_commit, "timestamp_utc": timestamp_utc})
    with RESULTS_CSV_PATH.open("a", newline="") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=CSV_COLUMNS)
        writer.writerows(rows)
    print(RESULTS_CSV_PATH)


if __name__ == "__main__":
    main(sys.argv[1:] or ["pair"])

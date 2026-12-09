"""E020: time one stories260K forward pass on the stand-in ROM in CEmu, three independent runs.

Runs program LLAMAI (bin/LLAMAI.8xp) headless in CEmu. The program reports the 31 timed repetitions of one forward
pass as 32 kHz timer ticks (min, median, max). Raw results go to runs.json; analysis.py writes results.csv.
Label: CEmu-standin-rom. Not a device number.
"""

import json
from pathlib import Path

from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent.parent
EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent
STAND_IN_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
PROGRAM_PATH = REPOSITORY_ROOT / "calc/infer_llama_stories260k/bin/LLAMAI.8xp"
PACKER_DIRECTORY = REPOSITORY_ROOT / "build/P3-T05.4.3"
GOLDEN_DIRECTORY = REPOSITORY_ROOT / "build/P3-T05.4.4"
LAUNCH_PROGRAM_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
EMULATED_MILLISECOND_BUDGET = 3_600_000
NUMBER_OF_INDEPENDENT_RUNS = 3
RUNS_JSON_PATH = EXPERIMENT_DIRECTORY / "runs.json"


def main() -> None:
    archive_files = sorted(PACKER_DIRECTORY.glob("LLW*.8xv")) + [PACKER_DIRECTORY / "LLTOK.8xv"]
    archive_files += sorted(GOLDEN_DIRECTORY.glob("*.8xv"))
    runs = []
    for run_index in range(NUMBER_OF_INDEPENDENT_RUNS):
        result = run_calculator_program_in_cemu(
            STAND_IN_ROM_PATH,
            [PROGRAM_PATH],
            LAUNCH_PROGRAM_KEY_SEQUENCE,
            work_directory=REPOSITORY_ROOT / f"build/E020_runs/run_{run_index}",
            rom_label="CEmu-standin-rom",
            max_emulated_milliseconds=EMULATED_MILLISECOND_BUDGET,
            archive_files_to_send=archive_files,
        )
        if result["run_status"] != "COMPLETE":
            raise RuntimeError(f"run {run_index} did not complete: {result}")
        runs.append({"run_index": run_index, "entries": result["entries"]})
        print(json.dumps({"run_index": run_index, "entries": result["entries"]}))
    RUNS_JSON_PATH.write_text(json.dumps(runs, indent=2) + "\n")


if __name__ == "__main__":
    main()

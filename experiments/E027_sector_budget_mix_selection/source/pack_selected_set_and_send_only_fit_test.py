"""E027 fit test: pack the selected INT8 set (selection.json) into .8xv files, check the sector model against the real
file sizes, then send every file with send-file archive in name order (one 1 s slice each) and stop at the first refusal.

Labels: CEmu-standin-rom. Send-only: no program is run.
Run from the repository root:
    PYTHONPATH=$PWD .venv/bin/python experiments/E027_sector_budget_mix_selection/source/pack_selected_set_and_send_only_fit_test.py
Writes build/E027_sector_mix/*.8xv and experiments/E027_sector_budget_mix_selection/results.csv.
"""

import csv
import json
import shutil
from pathlib import Path

from compiler.pack_stage2_mixed_into_appvars import build_stage2_mixed_appvars
from tools.archive_sector_model import count_sectors_next_fit
from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar
from tools.send_archive_files_in_cemu import send_archive_files_until_first_refusal

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
SELECTION_PATH = REPOSITORY_ROOT / "experiments/E027_sector_budget_mix_selection/selection.json"
PACKED_DIRECTORY = REPOSITORY_ROOT / "build/E027_sector_mix"
RESULTS_PATH = REPOSITORY_ROOT / "experiments/E027_sector_budget_mix_selection/results.csv"
STDERR_LOG_PATH = REPOSITORY_ROOT / "build/E027_sector_mix_stderr.log"


def main() -> None:
    selection = json.loads(SELECTION_PATH.read_text())
    appvars, _layout = build_stage2_mixed_appvars(selection["int8_matrices"])
    if PACKED_DIRECTORY.exists():
        shutil.rmtree(PACKED_DIRECTORY)
    PACKED_DIRECTORY.mkdir(parents=True)
    for name, payload in appvars.items():
        convert_raw_bytes_to_archived_appvar(payload, name, PACKED_DIRECTORY)
    files = sorted(PACKED_DIRECTORY.glob("*.8xv"))
    sector_count_from_real_sizes = count_sectors_next_fit([path.stat().st_size for path in files], overhead_bytes=0)
    if sector_count_from_real_sizes != selection["sectors_used_model"]:
        raise ValueError(f"model says {selection['sectors_used_model']} sectors, real sizes say {sector_count_from_real_sizes}")
    print(f"packed {len(files)} AppVars, {sector_count_from_real_sizes} sectors by the model (real sizes)")

    outcomes = send_archive_files_until_first_refusal(ROM_PATH, files, STDERR_LOG_PATH)
    rows = []
    accepted_count = 0
    for index, (file_name, file_size_bytes, accepted, refusal_text) in enumerate(outcomes):
        accepted_count += int(accepted)
        rows.append({"index": index, "file": file_name, "file_size_bytes": file_size_bytes, "accepted": int(accepted),
                     "accepted_count": accepted_count,
                     "label": "CEmu-standin-rom" if accepted else f"CEmu-standin-rom refusal: {refusal_text}"})
    with RESULTS_PATH.open("w", newline="") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"send-only fit test: tried {len(rows)}, accepted {accepted_count} of {len(files)}")


if __name__ == "__main__":
    main()

"""E025: which archive loads does CEmu accept? Sends the E024 mix AppVars one at a time (send-file archive, as the
runner does), in name order and in ascending size order, and records the first refusal. Host plus CEmu.

Usage (repository root): PYTHONPATH=$PWD .venv/bin/python experiments/E025_archive_capacity_in_cemu/source/measure_archive_capacity_in_cemu.py
Writes experiments/E025_archive_capacity_in_cemu/results.csv (CEmu-standin-rom).
"""

import csv
from pathlib import Path

from tools.run_calculator_program_in_cemu import DEFAULT_CEMU_HEADLESS_PATH, CemuRunError, HeadlessCemuSession

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
APPVAR_DIRECTORY = REPOSITORY_ROOT / "build/P4-T11.4.2"
WORK_DIRECTORY = REPOSITORY_ROOT / "build/E025_archive_capacity"
RESULTS_PATH = REPOSITORY_ROOT / "experiments/E025_archive_capacity_in_cemu/results.csv"
BOOT_MILLISECONDS = 3000
SLICE_MILLISECONDS = 1000


def send_in_order(order_name: str, files: list[Path], rows: list[dict]) -> None:
    session = HeadlessCemuSession(ROM_PATH, DEFAULT_CEMU_HEADLESS_PATH, WORK_DIRECTORY / f"{order_name}_stderr.log")
    cumulative_bytes = 0
    try:
        session.command("status")
        session.command(f"run {BOOT_MILLISECONDS}")
        for index, file_path in enumerate(files):
            size_bytes = file_path.stat().st_size
            try:
                session.command(f"send-file archive {file_path.resolve()}")
                session.command(f"run {SLICE_MILLISECONDS}")
                cumulative_bytes += size_bytes
                rows.append({"order": order_name, "index": index, "file": file_path.name, "size_bytes": size_bytes,
                             "accepted": 1, "cumulative_accepted_bytes": cumulative_bytes,
                             "label": "CEmu-standin-rom"})
            except CemuRunError as refusal:
                rows.append({"order": order_name, "index": index, "file": file_path.name, "size_bytes": size_bytes,
                             "accepted": 0, "cumulative_accepted_bytes": cumulative_bytes,
                             "label": f"CEmu-standin-rom refusal: {str(refusal)[-60:]}"})
                break  # the first refusal ends this order; later files are not sent
    finally:
        session.close()


def main() -> None:
    WORK_DIRECTORY.mkdir(parents=True, exist_ok=True)
    appvar_files = sorted(APPVAR_DIRECTORY.glob("*.8xv"))
    name_order = appvar_files
    ascending_size_order = sorted(appvar_files, key=lambda path: path.stat().st_size)
    rows: list[dict] = []
    send_in_order("name_order", name_order, rows)
    send_in_order("ascending_size", ascending_size_order, rows)
    with RESULTS_PATH.open("w", newline="") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for order_name in ("name_order", "ascending_size"):
        order_rows = [row for row in rows if row["order"] == order_name]
        last = order_rows[-1]
        print(order_name, "files tried", len(order_rows), "accepted bytes", last["cumulative_accepted_bytes"],
              "last accepted", last["accepted"], last["file"])


if __name__ == "__main__":
    main()

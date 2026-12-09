"""E026: where does TI-OS (inside CEmu) refuse an archived AppVar? Two series of same-size AppVars, one fresh emulator
session per series, each file sent with send-file archive followed by a 1 s slice. Stops at the first refusal.

Usage (repository root): PYTHONPATH=$PWD .venv/bin/python experiments/E026_archive_sector_rule/source/measure_archive_sector_rule_in_cemu.py
Writes experiments/E026_archive_sector_rule/results.csv (label CEmu-standin-rom).
"""

import csv
from pathlib import Path

from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar
from tools.send_archive_files_in_cemu import send_archive_files_until_first_refusal

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
WORK_DIRECTORY = REPOSITORY_ROOT / "build/E026_archive_sector_rule"
RESULTS_PATH = REPOSITORY_ROOT / "experiments/E026_archive_sector_rule/results.csv"
SERIES = [
    # (series name, name prefix, payload bytes, files to try)
    ("A_33872_bytes", "E26A", 33872, 50),
    ("B_16976_bytes", "E26B", 16976, 140),
]


def make_series_files(series_name: str, name_prefix: str, payload_bytes: int, count: int) -> list[Path]:
    series_directory = WORK_DIRECTORY / series_name
    series_directory.mkdir(parents=True, exist_ok=True)
    return [convert_raw_bytes_to_archived_appvar(bytes(payload_bytes), f"{name_prefix}{index:03d}", series_directory)
            for index in range(count)]


def send_series(series_name: str, files: list[Path], payload_bytes: int, rows: list[dict]) -> None:
    outcomes = send_archive_files_until_first_refusal(ROM_PATH, files, WORK_DIRECTORY / f"{series_name}_stderr.log")
    accepted_count = 0
    for index, (file_name, file_size_bytes, accepted, refusal_text) in enumerate(outcomes):
        accepted_count += int(accepted)
        rows.append({"series": series_name, "index": index, "file": file_name, "payload_bytes": payload_bytes,
                     "accepted": int(accepted), "accepted_count": accepted_count,
                     "label": "CEmu-standin-rom" if accepted else f"CEmu-standin-rom refusal: {refusal_text}"})


def main() -> None:
    WORK_DIRECTORY.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for series_name, name_prefix, payload_bytes, count in SERIES:
        files = make_series_files(series_name, name_prefix, payload_bytes, count)
        send_series(series_name, files, payload_bytes, rows)
    with RESULTS_PATH.open("w", newline="") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for series_name, _, _, _ in SERIES:
        series_rows = [row for row in rows if row["series"] == series_name]
        print(series_name, "tried", len(series_rows), "accepted", sum(row["accepted"] for row in series_rows))


if __name__ == "__main__":
    main()

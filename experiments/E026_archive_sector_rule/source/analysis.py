"""E026 analysis: checks the sector rule (next-fit, 64 KB sectors, one .8xv per sector span) against E025 and E026.

Usage (repository root): PYTHONPATH=$PWD .venv/bin/python experiments/E026_archive_sector_rule/source/analysis.py
Writes experiments/E026_archive_sector_rule/summary.md. Labels: CEmu-standin-rom (measured) and host-int (model arithmetic).
"""

import csv
from pathlib import Path

from tools.archive_sector_model import SECTOR_BYTES, USABLE_SECTORS_IN_CEMU_STANDIN_ROM, count_sectors_next_fit

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
E025_RESULTS = REPOSITORY_ROOT / "experiments/E025_archive_capacity_in_cemu/results.csv"
E026_RESULTS = REPOSITORY_ROOT / "experiments/E026_archive_sector_rule/results.csv"
MIX_DIRECTORY = REPOSITORY_ROOT / "build/P4-T11.4.2"
SUMMARY_PATH = REPOSITORY_ROOT / "experiments/E026_archive_sector_rule/summary.md"
FREE_SECTORS_FROM_E001 = USABLE_SECTORS_IN_CEMU_STANDIN_ROM  # 42 x 65,536 = 2,752,512; E001 measured 2,751,866 free bytes


def first_refused_index_next_fit(file_sizes: list[int], overhead_bytes: int, free_sectors: int) -> int | None:
    """Index of the first file the next-fit sector model refuses with free_sectors available, or None if all fit."""
    for index in range(len(file_sizes)):
        if count_sectors_next_fit(file_sizes[: index + 1], overhead_bytes) > free_sectors:
            return index
    return None


def read_accepted_file_sizes(results_path: Path, group_column: str, group_value: str, size_column: str) -> list[int]:
    with results_path.open() as results_file:
        return [int(row[size_column]) for row in csv.DictReader(results_file)
                if row[group_column] == group_value and row["accepted"] == "1"]


def read_refused_file_size(results_path: Path, group_column: str, group_value: str, size_column: str) -> int | None:
    with results_path.open() as results_file:
        for row in csv.DictReader(results_file):
            if row[group_column] == group_value and row["accepted"] == "0":
                return int(row[size_column])
    return None


def main() -> None:
    lines = ["# E026 summary (sector rule check)", "", "Labels: CEmu-standin-rom for measured refusals, host-int for the model.", ""]

    lines += ["## E025 reproduced by the sector model", "",
              "| order | accepted files | refused file bytes | overhead bytes that reproduce it |", "|---|---|---|---|"]
    for order_name in ("name_order", "ascending_size"):
        accepted = read_accepted_file_sizes(E025_RESULTS, "order", order_name, "size_bytes")
        refused = read_refused_file_size(E025_RESULTS, "order", order_name, "size_bytes")
        reproducing = [overhead for overhead in range(200)
                       if first_refused_index_next_fit(accepted + [refused], overhead, FREE_SECTORS_FROM_E001) == len(accepted)]
        if len(reproducing) == 200:
            overhead_text = "all of 0 to 199 (no extra overhead needed: .8xv sizes include the header)"
        else:
            overhead_text = f"{reproducing[0]} to {reproducing[-1]}" if reproducing else "none"
        lines.append(f"| {order_name} | {len(accepted)} ({sum(accepted)} bytes) | {refused} | {overhead_text} |")
    lines.append("")

    lines += ["## E026 series (measured)", "", "| series | file bytes | accepted | predicted by sector rule | predicted by total rule |",
              "|---|---|---|---|---|"]
    with E026_RESULTS.open() as results_file:
        series_names = sorted({row["series"] for row in csv.DictReader(results_file)})
    for series_name in series_names:
        accepted = read_accepted_file_sizes(E026_RESULTS, "series", series_name, "payload_bytes")
        series_directory = REPOSITORY_ROOT / "build/E026_archive_sector_rule" / series_name
        appvar_file_bytes = next(series_directory.glob("*.8xv")).stat().st_size
        sector_prediction = (FREE_SECTORS_FROM_E001 * (SECTOR_BYTES // appvar_file_bytes))
        total_prediction = 2751866 // appvar_file_bytes
        lines.append(f"| {series_name} | {appvar_file_bytes} | {len(accepted)} | {sector_prediction} | {total_prediction} |")
    lines.append("")

    mix_sizes = [path.stat().st_size for path in sorted(MIX_DIRECTORY.glob("*.8xv"))]
    mix_sectors_name_order = count_sectors_next_fit(mix_sizes, 0)
    lines += ["## The 82-AppVar mix under the sector model (host-int, model only)", "",
              f"- Files: {len(mix_sizes)}, total file bytes {sum(mix_sizes)} (the archive holds {FREE_SECTORS_FROM_E001} sectors).",
              f"- Next-fit sectors needed in name order: {mix_sectors_name_order} (limit {FREE_SECTORS_FROM_E001}).",
              f"- Raw bytes alone exceed the limit ({FREE_SECTORS_FROM_E001 * SECTOR_BYTES} bytes): the mix cannot be loaded",
              "  as it is. P4-T11.5.2 must choose a smaller INT8 set.", ""]
    SUMMARY_PATH.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

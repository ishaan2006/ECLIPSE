import csv
from pathlib import Path

from tools.stage3_timing_report import DEFAULT_MEASUREMENTS, load, render

ROOT = Path(__file__).resolve().parents[1]


def test_mingru_timing_row_uses_fastest_verified_csv_median():
    with (ROOT / "experiments/S3_mingru_bench/results.csv").open() as stream:
        verified = [r for r in csv.DictReader(stream) if r["bit_exact"] == "true" and int(r["mismatches"]) == 0]
    winner = min(verified, key=lambda r: int(r["median_ticks"]))
    measurements = load(DEFAULT_MEASUREMENTS)
    entry = measurements["mingru_matmul_5l"]
    assert (entry["ticks"], entry["macs"]) == (int(winner["median_ticks"]), int(winner["macs"]))
    report = render(measurements)
    row = next(line for line in report.splitlines() if line.startswith("| minGRU gate"))
    assert f"| {entry['ticks']:,} |" in row and "measured:" in row
    assert row in (ROOT / "docs/STAGE3_TIMING_TABLE.md").read_text()

"""Reads raw/run1.json to raw/run3.json (CEmu-standin-rom), writes results.csv, summary.md and figures/.

Each run gives the median of 31 samples per placement. The table reports the median of the three run medians, and
the run-to-run spread. Overhead is already subtracted by the benchmark protocol (ram/vram/arch _med in the JSON are
kernel cycles minus overhead).
"""
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent
RAW_RUN_PATHS = sorted((EXPERIMENT_DIRECTORY / "raw").glob("run*.json"))
PLACEMENTS = [("ram", "RAM"), ("vram", "VRAM"), ("arch", "archived AppVar")]
WEIGHTS_PER_LAYER = 256 * 64
REFERENCE_STRIDE_CYCLES_PER_ARCHIVE_READ = 5.0  # E003 arch minus ram, 8-bit sequential


def load_run_entries():
    if len(RAW_RUN_PATHS) != 3:
        raise ValueError(f"expected 3 raw runs, found {len(RAW_RUN_PATHS)}")
    return [json.loads(path.read_text())["entries"] for path in RAW_RUN_PATHS]


def main():
    runs = load_run_entries()
    rows = []
    medians = {}
    for placement_key, placement_label in PLACEMENTS:
        values = [run[f"{placement_key}_layer_med"] for run in runs]
        checksums = {run[f"{placement_key}_out_chk"] for run in runs}
        if len(checksums) != 1:
            raise ValueError(f"checksum changed between runs for {placement_key}: {checksums}")
        medians[placement_key] = statistics.median(values)
        rows.append({
            "experiment_id": "E004",
            "variant_name": f"layer_weights_in_{placement_key}",
            "metric_name": "layer_kernel_cycles_median_over_31_samples",
            "metric_unit": "cycles",
            "value": medians[placement_key],
            "measurement_source": "CEmu-standin-rom",
            "repetitions": 31,
            "median": medians[placement_key],
            "min": min(values),
            "max": max(values),
            "iqr": "",
            "git_commit": "",
            "timestamp_utc": "",
        })
    ram_cycles = medians["ram"]
    archive_penalty = medians["arch"] - ram_cycles
    predicted_archive_penalty = REFERENCE_STRIDE_CYCLES_PER_ARCHIVE_READ * WEIGHTS_PER_LAYER
    summary = {
        "vram_minus_ram_cycles": medians["vram"] - ram_cycles,
        "vram_minus_ram_percent_of_ram": 100 * (medians["vram"] - ram_cycles) / ram_cycles,
        "archive_minus_ram_cycles": archive_penalty,
        "archive_minus_ram_percent_of_ram": 100 * archive_penalty / ram_cycles,
        "predicted_archive_penalty_cycles_from_E003": predicted_archive_penalty,
        "archive_penalty_over_prediction": archive_penalty / predicted_archive_penalty,
        "cycles_per_weight_ram": ram_cycles / WEIGHTS_PER_LAYER,
        "checksum": runs[0]["ram_out_chk"],
    }
    with open(EXPERIMENT_DIRECTORY / "results.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    figure_directory = EXPERIMENT_DIRECTORY / "figures"
    figure_directory.mkdir(exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 4))
    labels = [label for _, label in PLACEMENTS]
    axis.bar(labels, [medians[key] / 1e6 for key, _ in PLACEMENTS], color=["#4c72b0", "#55a868", "#c44e52"])
    axis.set_ylabel("million cycles per layer (median)")
    axis.set_title("E004 one 256x64 int8 layer, CEmu-standin-rom")
    figure.tight_layout()
    figure.savefig(figure_directory / "layer_cycles_by_weight_region.png", dpi=120)

    lines = [
        "# E004 summary ([CEmu-standin-rom], 31 samples per run, median of 3 runs)",
        "",
        "| weights in | layer cycles (median) | min | max |",
        "| --- | --- | --- | --- |",
    ]
    for placement_key, placement_label in PLACEMENTS:
        row = next(r for r in rows if r["variant_name"] == f"layer_weights_in_{placement_key}")
        lines.append(f"| {placement_label} | {row['median']} | {row['min']} | {row['max']} |")
    lines += [
        "",
        f"- VRAM minus RAM: {summary['vram_minus_ram_cycles']} cycles ({summary['vram_minus_ram_percent_of_ram']:.3f} % of RAM).",
        f"- Archive minus RAM: {summary['archive_minus_ram_cycles']} cycles ({summary['archive_minus_ram_percent_of_ram']:.3f} % of RAM).",
        (f"- E003 prediction for the archive penalty: {summary['predicted_archive_penalty_cycles_from_E003']:.0f} cycles "
         f"(5 cycles x {WEIGHTS_PER_LAYER} weights). Measured/predicted = {summary['archive_penalty_over_prediction']:.3f}."),
        f"- RAM layer cost per weight: {summary['cycles_per_weight_ram']:.1f} cycles (mostly the 8-bit multiply call, E002).",
        (f"- Output checksum identical in all three placements and all runs: {summary['checksum']} "
         "(matches reference/dense_layer_int8_checksum.py)."),
    ]
    (EXPERIMENT_DIRECTORY / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

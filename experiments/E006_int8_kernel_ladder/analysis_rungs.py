"""Reads the rung runs in raw/ (CEmu-standin-rom), writes rung rows to results.csv and summary_rungs.md (P3-T03.1).

Rung 1 = plain C (program MLPINF, MLP_VARIANT=plain). Rung 2 = zero point (program MLPZINF, MLP_VARIANT=zero_point).
Each file is one CEmu run of 31 timed inferences (median) plus the bit-exact checks over 1000 images.
"""
import csv
import json
import statistics
from pathlib import Path

EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent
RUNG_FILE_PREFIXES = {"rung1_plain": "plain_c", "rung2_zero_point": "zero_point_c", "rung3_mlt": "mlt_asm"}
HOST_FNV1A_32_OF_LOGITS = 1676068399  # manifest.json of build/P2-T04 (host reference)
HOST_CORRECT_COUNT_1000 = 977


def load_rung_runs(prefix):
    paths = sorted(EXPERIMENT_DIRECTORY.glob(f"raw/{prefix}_run*.json"))
    if len(paths) != 3:
        raise ValueError(f"expected 3 runs for {prefix}, found {len(paths)}")
    entries = [json.loads(path.read_text())["entries"] for path in paths]
    for entry in entries:
        if entry["all1000_mism"] != 0 or entry["golden100_mism"] != 0:
            raise ValueError(f"{prefix}: logit mismatch in a run, not bit-exact")
        if entry["logits_fnv1a32"] != HOST_FNV1A_32_OF_LOGITS:
            raise ValueError(f"{prefix}: logits hash differs from the host")
        if entry["correct_1000"] != HOST_CORRECT_COUNT_1000:
            raise ValueError(f"{prefix}: correct count differs from the host")
    return [entry["mlp_inf1_med"] for entry in entries]


def main():
    rows = []
    medians = {}
    for prefix, rung_name in RUNG_FILE_PREFIXES.items():
        values = load_rung_runs(prefix)
        medians[rung_name] = statistics.median(values)
        rows.append({
            "experiment_id": "E006",
            "variant_name": f"mlp_int8_{rung_name}",
            "metric_name": "mlp_inference_kernel_cycles_median_over_31_samples",
            "metric_unit": "cycles",
            "value": medians[rung_name],
            "measurement_source": "CEmu-standin-rom",
            "repetitions": 31,
            "median": medians[rung_name],
            "min": min(values),
            "max": max(values),
            "iqr": "",
            "git_commit": "",
            "timestamp_utc": "",
        })
    saving_percent = 100 * (medians["plain_c"] - medians["zero_point_c"]) / medians["plain_c"]
    mlt_speedup_over_rung_2 = medians["zero_point_c"] / medians["mlt_asm"]
    results_path = EXPERIMENT_DIRECTORY / "results.csv"
    existing_rows = list(csv.DictReader(results_path.open())) if results_path.exists() else []
    existing_rows = [row for row in existing_rows if not row["variant_name"].startswith("mlp_int8_plain_c") and
                     not row["variant_name"].startswith("mlp_int8_zero_point_c")]
    with results_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(existing_rows)
        writer.writerows(rows)
    lines = [
        "# E006 rungs 1 to 3 summary ([CEmu-standin-rom], 31 timed inferences per run, 3 runs each)",
        "",
        "| rung | median cycles per inference | runs (min to max) | bit-exact on 1000 images |",
        "| --- | --- | --- | --- |",
        f"| 1 plain C (MLPINF) | {medians['plain_c']:.0f} | {min(load_rung_runs('rung1_plain'))} to {max(load_rung_runs('rung1_plain'))} | yes |",
        f"| 2 zero point (MLPZINF) | {medians['zero_point_c']:.0f} | {min(load_rung_runs('rung2_zero_point'))} to {max(load_rung_runs('rung2_zero_point'))} | yes |",
        f"| 3 MLT assembly (MLPMINF) | {medians['mlt_asm']:.0f} | {min(load_rung_runs('rung3_mlt'))} to {max(load_rung_runs('rung3_mlt'))} | yes |",
        "",
        f"Saving of rung 2 over rung 1: {saving_percent:.2f} % (hypothesis threshold 5 %, falsified).",
        f"Speed-up of rung 3 over rung 2: {mlt_speedup_over_rung_2:.2f} x (hypothesis band 4 x to 10 x).",
    ]
    (EXPERIMENT_DIRECTORY / "summary_rungs.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

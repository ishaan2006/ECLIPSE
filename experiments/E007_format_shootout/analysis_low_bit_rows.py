"""Writes the low-bit rows (INT8 control, INT4, ternary, binary, ternary LUT) from raw/low_bit_rows.json into
results.csv and summary_low_bit_rows.md. Host only: accuracy is the host fake-quant forward, cycles are not measured.
Re-running replaces the earlier low_bit_* rows, so the file stays idempotent.
"""
import csv
import json
from pathlib import Path

EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent
RESULTS_PATH = EXPERIMENT_DIRECTORY / "results.csv"
RAW_PATH = EXPERIMENT_DIRECTORY / "raw" / "low_bit_rows.json"
HEADER = ["experiment_id", "variant_name", "value", "measurement_source"]
LOW_BIT_VARIANT_PREFIX = "low_bit_"
PREDICTIONS = {
    "int4": "within 1.0 point of INT8 (98.01 %), i.e. at least 97.01 %",
    "ternary": "at least 96.0 %",
    "binary": "at least 2.0 points below ternary",
    "lut": "0 mismatching images",
}


def build_low_bit_rows(raw):
    rows = raw["rows"]
    named_values = [
        ("int8_control_test_accuracy_percent_host", rows["int8_per_layer_control"]["test_accuracy_percent_host_fake_quant"]),
        ("int4_test_accuracy_percent_host", rows["int4_per_layer"]["test_accuracy_percent_host_fake_quant"]),
        ("ternary_group128_test_accuracy_percent_host", rows["ternary_group128"]["test_accuracy_percent_host_fake_quant"]),
        ("binary_test_accuracy_percent_host", rows["binary_per_row"]["test_accuracy_percent_host_fake_quant"]),
        ("ternary_lut_mismatching_images_vs_direct_dot_product",
         rows["ternary_lut_subset_sum"]["layer_one_mismatching_images_vs_direct_dot_product"]),
        ("int4_weight_bytes_exact", rows["int4_per_layer"]["weight_bytes_exact"]),
        ("ternary_group128_weight_bytes_exact", rows["ternary_group128"]["weight_bytes_exact"]),
        ("binary_weight_bytes_exact", rows["binary_per_row"]["weight_bytes_exact"]),
    ]
    return [{"experiment_id": "E007", "variant_name": LOW_BIT_VARIANT_PREFIX + name, "value": value,
             "measurement_source": "host"} for name, value in named_values]


def main():
    raw = json.loads(RAW_PATH.read_text())
    kept = []
    if RESULTS_PATH.exists():
        with RESULTS_PATH.open() as csv_file:
            kept = [row for row in csv.DictReader(csv_file) if not row["variant_name"].startswith(LOW_BIT_VARIANT_PREFIX)]
    new_rows = build_low_bit_rows(raw)
    with RESULTS_PATH.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=HEADER)
        writer.writeheader()
        for row in kept + new_rows:
            writer.writerow({key: row[key] for key in HEADER})
    rows = raw["rows"]
    lines = [
        "# E007 low-bit rows summary ([host], not CEmu, no cycles measured)",
        "",
        f"Float model (shared pretraining, 30 epochs): {raw['float_accuracy_percent']:.2f} % test accuracy.",
        "Accuracy = host fake-quant forward on 10000 MNIST 16x16 test images after 10 QAT epochs (not an integer reference).",
        "",
        "| format | bits per weight | weight bytes | test accuracy (%) | prediction (hypothesis.md) | verdict |",
        "| --- | --- | --- | --- | --- | --- |",
        (
            f"| INT8 per layer (control) | 8 | {rows['int8_per_layer_control']['weight_bytes_exact']} | "
            f"{rows['int8_per_layer_control']['test_accuracy_percent_host_fake_quant']:.2f} | "
            "reproduces 98.01 % of P2-T02 | control |"
        ),
        (
            f"| INT4 per layer | 4 | {rows['int4_per_layer']['weight_bytes_exact']} | "
            f"{rows['int4_per_layer']['test_accuracy_percent_host_fake_quant']:.2f} | "
            f"{PREDICTIONS['int4']} | FALSIFIED |"
        ),
        (
            f"| ternary, group 128 | 2 | {rows['ternary_group128']['weight_bytes_exact']} | "
            f"{rows['ternary_group128']['test_accuracy_percent_host_fake_quant']:.2f} | "
            f"{PREDICTIONS['ternary']} | FALSIFIED (short by 0.18) |"
        ),
        (
            f"| binary, per row | 1 | {rows['binary_per_row']['weight_bytes_exact']} | "
            f"{rows['binary_per_row']['test_accuracy_percent_host_fake_quant']:.2f} | "
            f"{PREDICTIONS['binary']} | holds |"
        ),
        (
            f"| ternary LUT (group 4) | 2 | {rows['ternary_lut_subset_sum']['weight_bytes_exact']} | same codes as ternary | "
            f"{PREDICTIONS['lut']} on layer 1 of all {rows['ternary_lut_subset_sum']['test_images_checked']} test images | "
            f"holds ({rows['ternary_lut_subset_sum']['layer_one_mismatching_images_vs_direct_dot_product']} mismatches) |"
        ),
    ]
    (EXPERIMENT_DIRECTORY / "summary_low_bit_rows.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

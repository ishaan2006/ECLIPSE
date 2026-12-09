"""E015: byte counts and exact round trips of the two ternary packings on the real Stage 2 student codes (host only).

Writes raw/per_matrix.csv (one row per ternary matrix) and results.csv (protocol columns). No timing here.
"""

import csv
import datetime
import subprocess
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT))

from compiler.export_ternary_student_into_eclipse_ir import float_weights_for_student, load_student_checkpoint
from reference.ternary_group_quantizer import quantize_weight_matrix_to_ternary_groups_numpy
from reference.ternary_packing import (
    pack_ternary_codes_into_five_trits_per_byte,
    pack_ternary_codes_into_two_bit_slots,
    unpack_five_trits_per_byte_into_ternary_codes,
    unpack_two_bit_slots_into_ternary_codes,
)

EXPERIMENT_DIRECTORY = REPOSITORY_ROOT / "experiments/E015_ternary_packing"
STUDENT_CHECKPOINT = REPOSITORY_ROOT / "build/E016/none/student.pt"
EXPERIMENT_ID = "E015"


def git_commit_short() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPOSITORY_ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def main() -> None:
    checkpoint = load_student_checkpoint(STUDENT_CHECKPOINT)
    per_matrix_rows = []
    for layer_name, float_weights in float_weights_for_student(checkpoint):
        codes, _ = quantize_weight_matrix_to_ternary_groups_numpy(float_weights, 128)
        flat_codes = codes.reshape(-1)
        two_bit_bytes = pack_ternary_codes_into_two_bit_slots(flat_codes)
        five_trit_bytes = pack_ternary_codes_into_five_trits_per_byte(flat_codes)
        two_bit_round_trip_ok = np.array_equal(
            unpack_two_bit_slots_into_ternary_codes(two_bit_bytes, flat_codes.size), flat_codes)
        five_trit_round_trip_ok = np.array_equal(
            unpack_five_trits_per_byte_into_ternary_codes(five_trit_bytes, flat_codes.size), flat_codes)
        per_matrix_rows.append({
            "layer_name": layer_name,
            "number_of_codes": int(flat_codes.size),
            "two_bit_slot_bytes": int(two_bit_bytes.size),
            "five_trits_per_byte_bytes": int(five_trit_bytes.size),
            "two_bit_round_trip_exact": bool(two_bit_round_trip_ok),
            "five_trit_round_trip_exact": bool(five_trit_round_trip_ok),
        })

    raw_directory = EXPERIMENT_DIRECTORY / "raw"
    raw_directory.mkdir(parents=True, exist_ok=True)
    with (raw_directory / "per_matrix.csv").open("w", newline="") as per_matrix_file:
        writer = csv.DictWriter(per_matrix_file, fieldnames=list(per_matrix_rows[0]))
        writer.writeheader()
        writer.writerows(per_matrix_rows)

    total_codes = sum(row["number_of_codes"] for row in per_matrix_rows)
    total_two_bit = sum(row["two_bit_slot_bytes"] for row in per_matrix_rows)
    total_five_trit = sum(row["five_trits_per_byte_bytes"] for row in per_matrix_rows)
    round_trips_exact = all(row["two_bit_round_trip_exact"] and row["five_trit_round_trip_exact"]
                            for row in per_matrix_rows)
    timestamp_utc = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit = git_commit_short()
    measurements = [
        ("ternary_codes_total", "codes", total_codes),
        ("two_bit_slots_total_bytes", "bytes", total_two_bit),
        ("five_trits_per_byte_total_bytes", "bytes", total_five_trit),
        ("five_trit_to_two_bit_byte_ratio", "fraction", total_five_trit / total_two_bit),
        ("all_round_trips_exact", "boolean", int(round_trips_exact)),
    ]
    with (EXPERIMENT_DIRECTORY / "results.csv").open("w", newline="") as results_file:
        writer = csv.writer(results_file)
        writer.writerow(["experiment_id", "variant_name", "metric_name", "metric_unit", "value", "measurement_source",
                         "repetitions", "median", "min", "max", "iqr", "git_commit", "timestamp_utc"])
        for metric_name, metric_unit, value in measurements:
            writer.writerow([EXPERIMENT_ID, "student_e016_none", metric_name, metric_unit, value, "host-CPU", 1,
                             "", "", "", "", commit, timestamp_utc])
    print(f"codes {total_codes}, 2-bit {total_two_bit} B, 5-trit {total_five_trit} B, "
          f"ratio {total_five_trit / total_two_bit:.4f}, round trips exact {round_trips_exact}")


if __name__ == "__main__":
    main()

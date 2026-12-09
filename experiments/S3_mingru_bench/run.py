"""Rebuild the real fixtures and measure the seed plus eight minGRU variants."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from experiments.S3_k1_dense_kernel.evaluator import (
    ARTIFICE_STATE_PATH,
    LAUNCH_KEY_SEQUENCE,
    REAL_ROM_PATH,
    ROM_LABEL,
    build_candidate_program,
    compute_sha256_of_file,
)
from experiments.S3_mingru_bench.make_appvars import BUILD, pack
from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

CHANGES = (
    "K1 iter8 seed, patch per projection",
    "share activation patch within each pair",
    "reuse projection configuration when shifts match",
    "alternate gate/candidate by 128-row chunk",
    "dispatch on bank locality checked during AppVar load",
    "specialize straight-line shift epilogue",
    "apply rounding constant as an immediate",
    "merge signed rounding paths before arithmetic shift",
    "stream activation pairs into patched operands in assembly",
)
ROM_SHA = "381659b564a1c2fa2aa29ad54b0b95869e682e0fa1e15796099784f176f184e2"
STATE_SHA = "822ff4eb94f730d8dd7e19cc0e1a04f6410b450491629a05d3213d8097407d29"


def measure(iteration, appvars, manifest):
    source = BUILD / f"iteration_{iteration}.c"
    fixed_shift = manifest["shifts"][0]
    if iteration >= 5 and len(set(manifest["shifts"])) != 1:
        raise ValueError("Straight-line specialization needs one shared export shift")
    source.write_text(
        f"#define ITERATION {iteration}\n#define FIXED_SHIFT {fixed_shift}\n" + (HERE / "bench.c").read_text()
    )
    work = BUILD / f"iteration_{iteration}"
    program, size = build_candidate_program(source, work)
    result = run_calculator_program_in_cemu(
        REAL_ROM_PATH,
        [program],
        LAUNCH_KEY_SEQUENCE,
        work_directory=work / "cemu",
        rom_label=ROM_LABEL,
        archive_files_to_send=appvars,
        state_path=ARTIFICE_STATE_PATH,
    )
    (work / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    e = result["entries"]
    if (
        result["run_status"] != "COMPLETE"
        or e.get("outputs") != 2560
        or e.get("mismatches") != 0
        or e.get("output_hash") != manifest["output_fnv1a32"]
    ):
        raise ValueError(f"Iteration {iteration} failed verification: {result}")
    samples = [e[f"ticks{i:02}"] for i in range(1, 32)]
    if min(samples) <= 0:
        raise ValueError(f"Invalid timer values: {samples}")
    ticks = int(median(samples))
    q1, _, q3 = quantiles(samples, n=4, method="inclusive")
    return {
        "iteration": iteration,
        "parent": ("" if iteration == 0 else 2 if iteration == 4 else iteration - 1),
        "change": CHANGES[iteration],
        "measurement_source": f"[{ROM_LABEL}]",
        "repetitions": len(samples),
        "median_ticks": ticks,
        "min_ticks": min(samples),
        "max_ticks": max(samples),
        "iqr_ticks": q3 - q1,
        "macs": 655360,
        "ticks_per_mac": f"{ticks / 655360:.8f}",
        "ms_per_pass": f"{ticks * 1000 / 32768:.3f}",
        "bit_exact": "true",
        "mismatches": e["mismatches"],
        "crossing_chunks": e["crossing_chunks"],
        "outputs": e["outputs"],
        "output_fnv1a32": f"{e['output_hash']:08x}",
        "binary_bytes": size,
        "program_sha256": compute_sha256_of_file(program),
        "source_sha256": compute_sha256_of_file(source),
        "fixture_sha256": manifest["fixture_sha256"],
        "weights_sha256": manifest["weights_blob_sha256"],
        "samples_ticks": " ".join(map(str, samples)),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iteration", type=int, choices=range(9), help="Run a single build without replacing the CSV")
    iteration = parser.parse_args().iteration
    for path, expected in ((REAL_ROM_PATH, ROM_SHA), (ARTIFICE_STATE_PATH, STATE_SHA)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected OS 5.8.2 fixture: {path}")
    files, manifest = pack()
    rows = []
    for i in range(9) if iteration is None else [iteration]:
        row = measure(i, files, manifest)
        print(f"{i}: {row['median_ticks']} ticks, {row['mismatches']} mismatches", flush=True)
        rows.append(row)
    if iteration is None:
        temp = HERE / "results.csv.tmp"
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(HERE / "results.csv")


if __name__ == "__main__":
    main()

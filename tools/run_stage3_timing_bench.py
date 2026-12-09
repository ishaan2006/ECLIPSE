"""Refresh golden/stage3_timing/measurements.json by running the existing kernel evaluators in headless CEmu (run on the Mac).

    python -m tools.run_stage3_timing_bench --dry-run        # list what would run
    python -m tools.run_stage3_timing_bench                  # run K1, K5, K6, K8 on their best committed candidates
    python -m tools.run_stage3_timing_bench --only k6_top32
    python -m tools.stage3_timing_report --write docs/STAGE3_TIMING_TABLE.md

Needs the real ROM and the Mac cemu-headless build, so it cannot run in the Linux sandbox. Each evaluator prints JSON; the tick count is
found by key name. A bench that fails keeps its old measurement and the failure is printed, never silently replaced.
To add a stage from the report's "still to write" list: write the calc program, give it an evaluator, and add one line to BENCHES.
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEASUREMENTS = ROOT / "golden/stage3_timing/measurements.json"
ROM_LABEL = "CEmu-ti84ce-os5.8.2"

# key: (evaluator, candidate, tick key in the evaluator's JSON, extra fields to copy into measurements.json)
BENCHES = {
    "k1_dense": ("experiments/S3_k1_dense_kernel/evaluator.py", "experiments/S3_k1_dense_kernel/best_opus_iter8.c", "median_ticks", {"macs": 360448}),
    "k5_divisions": ("experiments/S3_k5_divisions/evaluator.py", "experiments/S3_k5_divisions/best_divisions.c", "median_ticks", {}),
    "k6_top32": ("experiments/S3_k6_top32/evaluator.py", "experiments/S3_k6_top32/best_top32.c", "median_ticks", {}),
    "k8_flash_read": ("experiments/S3_k8_flash_weight_order/evaluator.py", "", "k8_ticks", {}),
}


def find_key(value, key: str):
    """Depth-first search for `key` in nested JSON; the evaluators nest it differently."""
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for child in value.values():
            found = find_key(child, key)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = find_key(child, key)
            if found is not None:
                return found
    return None


def parse_output(text: str, key: str):
    """The evaluators print one JSON document, possibly after log lines. Parse from the first '{' that yields valid JSON."""
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        try:
            document = json.loads(text[start:])
        except json.JSONDecodeError:
            continue
        found = find_key(document, key)
        if found is not None:
            return int(float(found))
    return None


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", action="append", choices=sorted(BENCHES))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    measurements = json.loads(MEASUREMENTS.read_text(encoding="utf-8")) if MEASUREMENTS.exists() else {}
    failures = 0
    for key in args.only or list(BENCHES):
        evaluator, candidate, tick_key, extra = BENCHES[key]
        command = [sys.executable, evaluator] + ([candidate] if candidate else [])
        print(("would run: " if args.dry_run else "running: ") + " ".join(command))
        if args.dry_run:
            continue
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
        ticks = parse_output(result.stdout, tick_key) if result.returncode == 0 else None
        if ticks is None:
            failures += 1
            print(f"FAILED {key}: exit {result.returncode}, no {tick_key!r} in output\n{result.stderr[-400:]}")
            continue
        previous = measurements.get(key, {})
        measurements[key] = {**previous, "ticks": ticks, **extra, "source": ROM_LABEL, "commit": git_head(),
                             "measured_on": datetime.date.today().isoformat()}
        print(f"  {key}: {ticks} ticks (was {previous.get('ticks')})")
    if not args.dry_run:
        MEASUREMENTS.write_text(json.dumps(measurements, indent=2) + "\n", encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

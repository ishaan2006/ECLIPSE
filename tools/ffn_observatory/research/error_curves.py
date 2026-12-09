"""Row-level error curves (R04) for saved, unprotected eval_rows records.

All confidence intervals resample independent rows, retaining within-row digit
correlation. Input data are never loaded by path; callers pass saved records.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

ERROR_CURVES_VERSION = "error-curves-v1"
_FORBIDDEN_SPLITS = {"probe", "final_eval", "frozen_probe", "protected", "held_out", "held-out"}


def _digits(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    if not text.isdigit():
        raise ValueError(f"operand must contain decimal digits only: {value!r}")
    return text


def _is_error(row: Mapping[str, Any]) -> bool | None:
    if "error" in row:
        value = row["error"]
        if value is None or isinstance(value, bool):
            return value
        raise ValueError("error must be bool or null")
    value = row.get("correct")
    if value is None:
        return None
    if not isinstance(value, bool):
        raise TypeError("correct must be bool or null")
    return not value


def aggregate_error_curves(
    rows: Iterable[Mapping[str, Any]], *, seed: int, bootstrap_samples: int = 1000,
    confidence: float = 0.95, pool_modes: bool = False,
) -> dict[str, Any]:
    """Summarize row error rates by operand length, digit positions and labels.

    Row fields: row_id, split (optional), operand(s), source_digits, output_digits,
    repeated_digit_pattern (optional), category, decode_mode, correct/error.
    A position observation is erroneous when its explicit flag is true, or when
    its value is explicitly different from the paired reference value.
    """
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    prepared: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ordinal, raw in enumerate(rows):
        if not isinstance(raw, Mapping):
            raise TypeError("each eval row must be an object")
        split = raw.get("split")
        if split in _FORBIDDEN_SPLITS:
            raise ValueError(f"protected split {split!r} cannot be analyzed")
        row_id = str(raw.get("row_id", ordinal))
        if row_id in seen:
            raise ValueError(f"duplicate row_id {row_id!r}")
        seen.add(row_id)
        mode = raw.get("decode_mode")
        if not isinstance(mode, str) or not mode:
            raise ValueError(f"row {row_id!r} requires decode_mode")
        operands_raw = raw.get("operands")
        if operands_raw is None and raw.get("operand") is not None:
            operands_raw = [raw["operand"]]
        operands = [_digits(item) for item in operands_raw] if operands_raw is not None else []
        if any(item is None for item in operands):
            raise ValueError("operands cannot contain null")
        source = _digits(raw.get("source_digits"))
        output = _digits(raw.get("output_digits"))
        err = _is_error(raw)
        prepared.append({"row_id": row_id, "mode": mode, "category": raw.get("category"),
                         "operands": operands, "source": source, "output": output,
                         "repeated": raw.get("repeated_digit_pattern"), "error": err,
                         "source_errors": raw.get("source_digit_errors"),
                         "output_errors": raw.get("output_digit_errors")})

    if not pool_modes and len({row["mode"] for row in prepared}) > 1:
        raise ValueError("decode modes cannot be pooled unless pool_modes=True")
    rng = random.Random(seed)
    buckets: dict[tuple[str, str, str], list[bool]] = defaultdict(list)
    # Null correctness is counted in denominators, but not as a correct/error event;
    # therefore bucket rates are undefined unless every row has a verdict.
    def add(key: tuple[str, str, str], value: bool | None) -> None:
        if value is not None:
            buckets[key].append(value)

    expected_keys: set[tuple[str, str, str]] = set()
    for row in prepared:
        mode = "pooled" if pool_modes else row["mode"]
        for index, digits in enumerate(row["operands"]):
            key = ("operand_length", f"operand_{index}:{len(digits)}", mode)
            expected_keys.add(key)
            add(key, row["error"])
            seen_digits: set[str] = set()
            for digit_index, digit in enumerate(reversed(digits)):
                if digit in seen_digits:
                    continue
                seen_digits.add(digit)
                pos = f"operand_{index}:from_right_{digit_index}"
                key = ("source_digit_index", pos, mode)
                expected_keys.add(key)
                position_errors = row["source_errors"]
                value = (position_errors[digit_index] if isinstance(position_errors, list)
                         and digit_index < len(position_errors) else row["error"])
                add(key, value)
            repeated = row["repeated"]
            if repeated is None:
                repeated = any(len(set(item)) < len(item) for item in row["operands"])
            key = ("repeated_digit_pattern", "repeated" if repeated else "no_repeat", mode)
            expected_keys.add(key)
            add(key, row["error"])
        if row["output"] is not None:
            for index in range(len(row["output"])):
                key = ("output_digit_index", f"from_right_{index}", mode)
                expected_keys.add(key)
                errors = row["output_errors"]
                add(key, errors[index] if isinstance(errors, list) and index < len(errors) else row["error"])
        if row["category"] is not None:
            key = ("category", str(row["category"]), mode)
            expected_keys.add(key)
            add(key, row["error"])
        key = ("mode", row["mode"], mode)
        expected_keys.add(key)
        add(key, row["error"])
    # Preserve unobserved output columns through the maximum source width. The
    # rows are eligible for each such bucket only when their output has a digit.
    max_output_width = max((len(row["output"]) for row in prepared if row["output"] is not None), default=0)
    max_source_width = max((len(item) for row in prepared for item in row["operands"]), default=0)
    for index in range(max(max_output_width, max_source_width)):
        for mode in ({"pooled"} if pool_modes else {row["mode"] for row in prepared}):
            expected_keys.add(("output_digit_index", f"from_right_{index}", mode))

    results = []
    for dimension, bucket, mode in sorted(expected_keys):
        observations = buckets.get((dimension, bucket, mode), [])
        denominator = sum(1 for row in prepared if _belongs(row, dimension, bucket, mode, pool_modes))
        numerator = sum(observations)
        rate = numerator / denominator if denominator and len(observations) == denominator else None
        interval = None
        if rate is not None:
            row_rates = [_row_bucket_error(row, dimension, bucket) for row in prepared
                         if _belongs(row, dimension, bucket, mode, pool_modes)]
            boot = [sum(sample) / len(sample) for sample in
                    ([row_rates[rng.randrange(len(row_rates))] for _ in row_rates]
                     for _ in range(bootstrap_samples))]
            boot.sort()
            tail = (1 - confidence) / 2
            interval = [boot[int(tail * (bootstrap_samples - 1))],
                        boot[int((1 - tail) * (bootstrap_samples - 1))]]
        results.append({"dimension": dimension, "bucket": bucket, "decode_mode": mode,
                        "errors": numerator, "denominator": denominator, "rate": rate,
                        "confidence_interval": interval,
                        "interval_method": "seeded_row_bootstrap_percentile"})
    return {"schema": ERROR_CURVES_VERSION, "seed": seed, "bootstrap_samples": bootstrap_samples,
            "confidence": confidence, "mode_pooling": "explicit" if pool_modes else "separate",
            "row_count": len(prepared), "buckets": results}


def _belongs(row: Mapping[str, Any], dimension: str, bucket: str, mode: str, pool_modes: bool) -> bool:
    if not pool_modes and row["mode"] != mode:
        return False
    if dimension == "mode": return row["mode"] == bucket
    if dimension == "category": return str(row["category"]) == bucket
    if dimension == "operand_length":
        try: operand_index, length = bucket.split(":")
        except ValueError: return False
        index = int(operand_index.removeprefix("operand_"))
        return index < len(row["operands"]) and len(row["operands"][index]) == int(length)
    if dimension == "repeated_digit_pattern":
        repeated = row["repeated"]
        if repeated is None: repeated = any(len(set(item)) < len(item) for item in row["operands"])
        return ("repeated" if repeated else "no_repeat") == bucket
    if dimension == "output_digit_index": return row["output"] is not None and int(bucket.removeprefix("from_right_")) < len(row["output"])
    if dimension == "source_digit_index":
        op, pos = bucket.split(":")
        index = int(op.removeprefix("operand_")); digit_index = int(pos.removeprefix("from_right_"))
        return index < len(row["operands"]) and digit_index < len(row["operands"][index])
    return False


def _row_bucket_error(row: Mapping[str, Any], dimension: str, bucket: str) -> float:
    if dimension == "source_digit_index":
        pos = int(bucket.split(":")[1].removeprefix("from_right_"))
        vals = row["source_errors"]
        if isinstance(vals, list) and pos < len(vals): return float(vals[pos])
    if dimension == "output_digit_index":
        pos = int(bucket.removeprefix("from_right_")); vals = row["output_errors"]
        if isinstance(vals, list) and pos < len(vals): return float(vals[pos])
    return float(row["error"])


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON file containing an array of eval_rows-style objects")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--pool-modes", action="store_true")
    args = parser.parse_args()
    rows = json.loads(args.input.read_text(encoding="utf-8"))
    report = aggregate_error_curves(rows, seed=args.seed, bootstrap_samples=args.bootstrap_samples,
                                    pool_modes=args.pool_modes)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    _main()

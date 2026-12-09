"""[host-int] End-to-end Stage 3 integer replay and honest paired row outcomes.

The runner consumes already-tokenized prompts and delegates arithmetic to the frozen
Stage 3 integer student reference. QAT rows are supplied as explicit outcome records;
missing QAT execution or outcome data stays unknown and cannot become a measured gap.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from reference.stage3_integer_student_reference import generate_greedy_tokens

INTEGER_LABEL = "[host-int]"
QAT_LABEL = "[host]"


def run_integer_golden_cases(weights: dict, golden_directory: Path) -> list[dict]:
    """Replay all golden manifest prompts and byte-compare generated tokens/logit hashes."""
    root = Path(golden_directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("measurement_source") != INTEGER_LABEL:
        raise ValueError("golden manifest is not labeled [host-int]")
    results = []
    for vector in manifest.get("vectors", []):
        case_name = vector["input_file"].removesuffix("_input.bin")
        prompt = list(np.frombuffer((root / vector["input_file"]).read_bytes(), dtype="<u2").astype(np.int64))
        if prompt != vector.get("prompt_token_ids"):
            raise ValueError(f"{case_name}: binary prompt disagrees with manifest")
        expected_bytes = (root / vector["expected_file"]).read_bytes()
        if len(expected_bytes) % 6:
            raise ValueError(f"{case_name}: malformed golden output byte length")
        expected = [struct.unpack_from("<HI", expected_bytes, offset) for offset in range(0, len(expected_bytes), 6)]
        if len(expected) != len(vector["generated_token_ids"]):
            raise ValueError(f"{case_name}: output tokens and hashes have different lengths")
        tokens, hashes = generate_greedy_tokens(weights, prompt, len(expected), end_token_id=5)
        actual = list(zip(tokens, hashes, strict=True))
        byte_exact = b"".join(struct.pack("<HI", token, fingerprint) for token, fingerprint in actual) == expected_bytes
        results.append({
            "row_id": case_name,
            "label": INTEGER_LABEL,
            "status": "matched" if byte_exact else "mismatch",
            "byte_exact": byte_exact,
            "generated_token_count": len(tokens),
            "logit_hash_count": len(hashes),
            "expected_sha256": hashlib.sha256(expected_bytes).hexdigest(),
            "actual_sha256": hashlib.sha256(b"".join(struct.pack("<HI", t, h) for t, h in actual)).hexdigest(),
        })
    return results


def pair_row_outcomes(
    row_ids: list[str],
    qat_outcomes: dict[str, bool | None],
    integer_outcomes: dict[str, bool | None],
) -> dict:
    """Pair correctness values by stable row id; absent or null outcomes remain unknown."""
    if len(row_ids) != len(set(row_ids)) or any(not isinstance(row, str) or not row for row in row_ids):
        raise ValueError("row_ids must contain unique non-empty strings")
    rows = []
    counts = {"qat_only_correct": 0, "integer_only_correct": 0, "both_correct": 0, "both_incorrect": 0, "unknown": 0}
    for row_id in row_ids:
        qat = qat_outcomes.get(row_id)
        integer = integer_outcomes.get(row_id)
        if (qat is not None and type(qat) is not bool) or (integer is not None and type(integer) is not bool):
            raise ValueError(f"row {row_id!r} outcomes must be bool or null")
        if qat is None or integer is None:
            classification = "unknown"
        elif qat and integer:
            classification = "both_correct"
        elif qat:
            classification = "qat_only_correct"
        elif integer:
            classification = "integer_only_correct"
        else:
            classification = "both_incorrect"
        counts[classification] += 1
        rows.append({"row_id": row_id, "qat_correct": qat, "qat_label": QAT_LABEL if qat is not None else None,
                     "integer_correct": integer, "integer_label": INTEGER_LABEL if integer is not None else None,
                     "classification": classification})
    comparable = len(row_ids) - counts["unknown"]
    return {"labels": {"qat": QAT_LABEL, "integer": INTEGER_LABEL}, "status": "complete" if comparable else "unknown",
            "paired_rows": len(row_ids), "comparable_rows": comparable, "counts": counts, "rows": rows,
            "integer_minus_qat_correct_count": (counts["integer_only_correct"] - counts["qat_only_correct"])
            if comparable == len(row_ids) else None}


def run_raw_integer_prompts(weights: dict, prompts: list[dict[str, Any]]) -> list[dict]:
    """Execute raw greedy prompts; this intentionally matches golden mode without calc injection."""
    outcomes = []
    for prompt in prompts:
        row_id = prompt.get("row_id")
        token_ids = prompt.get("token_ids")
        token_count = prompt.get("new_token_count", 32)
        if not isinstance(row_id, str) or not row_id or not isinstance(token_ids, list) or not token_ids:
            raise ValueError("each prompt needs a row_id and non-empty token_ids")
        if any(type(token) is not int or not 0 <= token < 1024 for token in token_ids):
            raise ValueError(f"row {row_id!r} token_ids must be integer IDs in [0, 1023]")
        if type(token_count) is not int or token_count < 0:
            raise ValueError(f"row {row_id!r} new_token_count must be non-negative")
        tokens, hashes = generate_greedy_tokens(weights, token_ids, token_count, end_token_id=5)
        outcomes.append({"row_id": row_id, "label": INTEGER_LABEL, "generated_token_ids": tokens,
                         "logit_fnv1a32": hashes, "status": "complete"})
    return outcomes


def main() -> None:
    """Small CLI to verify committed goldens against an exported Stage 3 integer IR."""
    import argparse

    from compiler.export_stage3_student_into_eclipse_ir import load_stage3_ir

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="exported model.json (weights.bin beside it)")
    parser.add_argument("--golden", type=Path, default=Path("golden/stage3"))
    args = parser.parse_args()
    results = run_integer_golden_cases(load_stage3_ir(args.model), args.golden)
    print(json.dumps({"label": INTEGER_LABEL, "results": results}, indent=2, sort_keys=True))
    if any(not row["byte_exact"] for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

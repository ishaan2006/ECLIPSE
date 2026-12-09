#!/usr/bin/env python3
"""Owner-run overlap check: are any probes in a candidate probe file also in the 150-row arithmetic eval?

Prints only counts and probe indices. It never prints or writes eval text, never writes files, and does not
register a candidate or touch the O47 eval ledger. Exit status: 0 no overlap, 1 overlap found, 2 error.
Only the normalized user-prompt hashes of the eval rows are kept in memory, and they are discarded after the comparison.

Usage:
    PYTHONPATH=$PWD .venv/bin/python tools/probe_eval_overlap_check.py --probes PROBES.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tools.ffn_observatory.research.probe_split import all_user_turn_hashes, prompt_hash, user_prompt_text

DEFAULT_EVAL_PATH = REPOSITORY_ROOT / "datasets/stage3_chat/arithmetic/arith_unit_eval.jsonl"


class CheckError(Exception):
    """Carries a message with no file content in it."""


def _hashes(path: Path, label: str, *, every_user_turn: bool = False) -> list[tuple[int, str]]:
    if not path.is_file():
        raise CheckError(f"{label} file not found")
    pairs = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise CheckError(f"{label} line {line_number} is not valid JSON") from None
            try:
                if every_user_turn:
                    pairs.extend((len(pairs), digest) for digest in all_user_turn_hashes(row))
                else:
                    pairs.append((len(pairs), prompt_hash(user_prompt_text(row))))
            except (ValueError, KeyError, TypeError):
                raise CheckError(f"{label} line {line_number} has no usable user turn") from None
    return pairs


def check(probes_path: Path, eval_path: Path) -> tuple[int, list[int], int, int]:
    """Return (overlap count, overlapping probe indices, probe rows, eval rows). Only hashes are compared."""
    eval_pairs = _hashes(eval_path, "eval", every_user_turn=True)
    eval_hashes = {digest for _, digest in eval_pairs}
    probe_pairs = _hashes(probes_path, "probe")
    overlapping = [index for index, digest in probe_pairs if digest in eval_hashes]
    eval_rows = len({index for index, _ in eval_pairs})
    return len(overlapping), overlapping, len(probe_pairs), eval_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--probes", required=True, type=Path)
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    arguments = parser.parse_args(argv)
    try:
        overlap_count, indices, probe_count, eval_row_count = check(arguments.probes, arguments.eval_path)
    except CheckError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"probes_checked={probe_count} eval_rows_compared={eval_row_count}")
    print(f"overlapping_probes={overlap_count}")
    print("probe_indices=" + ",".join(str(index) for index in indices))
    return 0 if overlap_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

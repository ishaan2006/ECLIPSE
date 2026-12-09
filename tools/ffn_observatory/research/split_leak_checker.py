"""R09 split overlap checks with opaque protected-split handling [host].

Protected rows are never accepted as input. A registered opaque fixture carries
precomputed fingerprints and a content hash, and access is audited by the split
guard before its aggregate overlap findings are returned.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .split_access import _log

NORMALIZATION_VERSION = "r09-expr-v1-ws-and-commutative-order"
_CALC = re.compile(r"<calc>(.*?)</calc>", re.IGNORECASE | re.DOTALL)
_NUM = re.compile(r"\d+")


def _row_fields(row: dict) -> tuple[str, str, str]:
    turns = row.get("turns", [])
    user = next((x.get("text") for x in turns if x.get("role") == "user"), row.get("text", ""))
    answer = next((x.get("text") for x in turns if x.get("role") in ("bot", "assistant")), "")
    expr = row.get("expression") or row.get("gold_expression")
    if not expr and isinstance(answer, str):
        match = _CALC.search(answer)
        expr = match.group(1) if match else ""
    if not isinstance(user, str) or not isinstance(expr, str):
        raise TypeError("each split row needs text and expression strings")
    return user, answer if isinstance(answer, str) else "", expr


def _expr_key(expression: str) -> str:
    compact = "".join(expression.split())
    # Spec operators are + and *; canonicalize operand order for these only.
    match = re.fullmatch(r"(\d+)([+*])(\d+)", compact)
    if match:
        left, op, right = match.groups()
        return f"{min(left, right)}{op}{max(left, right)}"
    return compact


def _signatures(row: dict) -> dict[str, str]:
    user, answer, expr = _row_fields(row)
    return {
        "exact_text": hashlib.sha256((user + "\0" + answer).encode()).hexdigest(),
        "normalized_expression": hashlib.sha256(_expr_key(expr).encode()).hexdigest(),
        "near_duplicate_family": hashlib.sha256((" ".join(_NUM.sub("#", user.casefold()).split()) + "\0" +
                                                   re.sub(r"\d+", "#", _expr_key(expr))).encode()).hexdigest(),
    }


def opaque_split_fixture(rows: Iterable[dict], *, split: str, split_hash: str | None = None) -> dict:
    """Build hash-only registry payload; never includes protected row text."""
    signatures = [_signatures(row) for row in rows]
    payload = json.dumps(signatures, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(payload).hexdigest()
    if split_hash is not None and split_hash != digest:
        raise ValueError("opaque fixture hash mismatch")
    return {"split": split, "status": "frozen", "sha256": digest, "row_count": len(signatures),
            "signatures": signatures}


@dataclass(frozen=True)
class LeakReport:
    splits: dict[str, dict[str, int | None]]
    findings: tuple[dict, ...]
    empty_splits: tuple[str, ...]
    normalization_version: str = NORMALIZATION_VERSION


def check_splits(splits: dict[str, list[dict] | dict], *, registry: dict, log_path: Path,
                 manifests: dict[str, dict] | None = None) -> LeakReport:
    """Compare development rows with each other and opaque protected fixtures."""
    normalized: dict[str, list[dict[str, str]]] = {}
    row_counts: dict[str, int | None] = {}
    protected_names = {name for name, data in splits.items() if isinstance(data, dict)}
    for name, data in splits.items():
        if isinstance(data, dict):
            if name not in registry or data.get("sha256") != registry[name].get("sha256"):
                raise ValueError(f"protected split {name!r} is not registered with matching hash")
            if data.get("status") != "frozen" or registry[name].get("status") != "frozen":
                raise ValueError("protected split fixture must be frozen")
            _log(log_path, principal="data_diagnostics", purpose="split leak comparison", split=name,
                 decision="allowed", reason="opaque hashed fixture", candidate_id=None,
                 split_hash=data["sha256"], output_scope="aggregate findings")
            signatures = data.get("signatures")
            if not isinstance(signatures, list):
                raise TypeError("opaque fixture must carry signatures")
            normalized[name] = signatures
            row_counts[name] = data.get("row_count")
        else:
            normalized[name] = [_signatures(row) for row in data]
            row_counts[name] = len(data)
    findings: list[dict] = []
    metrics = ("exact_text", "normalized_expression", "near_duplicate_family")
    training = normalized.get("training", [])
    for other in ("selection", "final_eval", "probe"):
        if other not in normalized:
            continue
        for metric in metrics:
            train_set = {r[metric] for r in training}
            overlap = sum(r[metric] in train_set for r in normalized[other])
            if overlap:
                findings.append({"left": "training", "right": other, "kind": metric, "overlap_rows": overlap})
    if manifests:
        for split, manifest in manifests.items():
            declared = set(manifest.get("training_splits", ()))
            if split in declared and split in protected_names:
                findings.append({"left": "training_manifest", "right": split, "kind": "declared_split_overlap",
                                 "overlap_rows": None})
            missing = sorted(declared - set(splits))
            for missing_split in missing:
                findings.append({"left": "training_manifest", "right": missing_split,
                                 "kind": "unresolved_declared_split", "overlap_rows": None})
    return LeakReport({name: {"row_count": row_counts[name], "coverage_rows": row_counts[name]}
                       for name in splits}, tuple(findings), tuple(n for n, c in row_counts.items() if c == 0))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare split fingerprints (R09); protected inputs must be opaque.")
    parser.add_argument("splits", type=Path, help="JSON object with training/selection and opaque protected fixtures")
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--access-log", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = json.loads(args.splits.read_text(encoding="utf-8"))
    report = check_splits(payload, registry=json.loads(args.registry.read_text(encoding="utf-8")),
                          log_path=args.access_log)
    print(json.dumps(report.__dict__, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Resolved-run configuration comparison for R121.

The comparison is deterministic and keeps path spelling separate from the
content identity of files. Unknown fields are surfaced explicitly.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
PRESENTATION_FIELDS = frozenset({"display_name", "label", "color", "plot_title", "notes"})
KNOWN_ROOT_FIELDS = frozenset({
    "config", "defaults", "model_hash", "data_hash", "tokenizer_hash", "code_revision",
    "environment", "decoding", "intervention", "quantization", "seed", "evaluation_protocol",
    "input_path", "checkpoint_path", "tokenizer_path", "presentation",
})


def sha256_file(path: str | Path) -> str:
    """Hash a file in bounded chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key in sorted(value):
            path = f"{prefix}.{key}" if prefix else str(key)
            result.update(_flatten(value[key], path))
        return result
    return {prefix: value}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compare_resolved_runs(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    """Compare resolved run manifests.

    Root file paths are aliases when their corresponding ``*_hash`` values
    match. Unknown root keys are included in ``unknown_fields`` and compared,
    never dropped. JSON object key order has no meaning.
    """
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        raise TypeError("both resolved runs must be mappings")
    left_flat, right_flat = _flatten(left), _flatten(right)
    paths = {"input_path": "data_hash", "checkpoint_path": "model_hash", "tokenizer_path": "tokenizer_hash"}
    changes = []
    for key in sorted(set(left_flat) | set(right_flat)):
        before = left_flat.get(key, {"$state": "missing"})
        after = right_flat.get(key, {"$state": "missing"})
        if _canonical(before) == _canonical(after):
            continue
        if key in paths and left.get(paths[key]) and left.get(paths[key]) == right.get(paths[key]):
            continue
        root = key.split(".", 1)[0]
        category = "presentation" if root in PRESENTATION_FIELDS or root == "presentation" else "semantic"
        changes.append({"field": key, "before": before, "after": after, "category": category})
    unknown = sorted({key.split(".", 1)[0] for key in set(left_flat) | set(right_flat)
                      if key.split(".", 1)[0] not in KNOWN_ROOT_FIELDS and
                      key.split(".", 1)[0] not in PRESENTATION_FIELDS})
    return {
        "schema_version": SCHEMA_VERSION,
        "identical": not changes,
        "semantic_changes": [item for item in changes if item["category"] == "semantic"],
        "presentation_changes": [item for item in changes if item["category"] == "presentation"],
        "unknown_fields": unknown,
        "changes": changes,
    }

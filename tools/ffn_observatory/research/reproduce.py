"""Create and verify saved-artifact metric recipes (R123).

Recipes describe commands for people; this module never executes their command
strings. Reproduction uses a small declarative CSV query over a hashed artifact.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
HASH_LENGTH = 64
ALLOWED_OPERATIONS = frozenset({"count", "sum", "mean"})


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_hash(value: str, label: str) -> None:
    if not isinstance(value, str) or len(value) != HASH_LENGTH or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{label} must be a lowercase SHA-256 hex digest")


def create_recipe(*, run_hash: str, spec_hash: str, artifact_path: str, artifact_hash: str,
                  command: Sequence[str], working_directory: str, environment: Mapping[str, str],
                  query: Mapping[str, Any], expected_result: Any, access: Mapping[str, Any]) -> dict[str, Any]:
    """Build a validated recipe containing artifact references, never row data."""
    for value, label in ((run_hash, "run_hash"), (spec_hash, "spec_hash"), (artifact_hash, "artifact_hash")):
        _validate_hash(value, label)
    if not artifact_path or not working_directory or not command or any(not isinstance(arg, str) for arg in command):
        raise ValueError("artifact_path, working_directory, and a string command are required")
    _validate_query(query)
    protected = access.get("protected", False)
    if not isinstance(protected, bool):
        raise TypeError("access.protected must be boolean")
    if protected and not access.get("authorization_required", False):
        raise ValueError("protected recipes must require authorization")
    safe_access = {"protected": protected, "authorization_required": bool(protected)}
    return {
        "schema_version": SCHEMA_VERSION,
        "run_hash": run_hash,
        "spec_hash": spec_hash,
        "artifacts": [{"path": artifact_path, "sha256": artifact_hash}],
        "command": list(command),
        "working_directory": working_directory,
        "environment": dict(sorted(environment.items())),
        "query": dict(query),
        "expected_result": expected_result,
        "access": safe_access,
    }


def _validate_query(query: Mapping[str, Any]) -> None:
    if query.get("format") != "csv" or query.get("operation") not in ALLOWED_OPERATIONS:
        raise ValueError("query must specify format='csv' and operation count, sum, or mean")
    if query["operation"] != "count" and (not isinstance(query.get("column"), str) or not query["column"]):
        raise ValueError("sum and mean queries require a column")
    if query.get("operation") == "count" and "column" in query and not isinstance(query["column"], str):
        raise ValueError("query column must be a string")


def reproduce_recipe(recipe: Mapping[str, Any], *, artifact_root: str | Path,
                     authorized_protected_access: bool = False) -> dict[str, Any]:
    """Recompute a metric from an artifact after checking policy and its digest."""
    if recipe.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported recipe schema_version")
    access = recipe.get("access", {})
    if access.get("protected") and (not access.get("authorization_required") or not authorized_protected_access):
        raise PermissionError("protected metric reproduction requires explicit authorization")
    artifacts = recipe.get("artifacts")
    if not isinstance(artifacts, list) or len(artifacts) != 1:
        raise ValueError("recipe must reference exactly one artifact")
    root = Path(artifact_root).resolve()
    relative = Path(artifacts[0]["path"])
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError("artifact path escapes artifact_root")
    expected_hash = artifacts[0]["sha256"]
    _validate_hash(expected_hash, "artifact sha256")
    if not path.is_file():
        raise FileNotFoundError(f"artifact is missing: {relative}")
    actual_hash = sha256_file(path)
    if actual_hash != expected_hash:
        raise ValueError("artifact hash mismatch")
    query = recipe.get("query", {})
    _validate_query(query)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    operation = query["operation"]
    if operation == "count":
        result: Any = len(rows)
    else:
        column = query["column"]
        if reader.fieldnames is None or column not in reader.fieldnames:
            raise ValueError(f"query column is absent from artifact: {column}")
        try:
            values = [float(row[column]) for row in rows]
        except (TypeError, ValueError) as error:
            raise ValueError(f"query column contains a non-numeric value: {column}") from error
        if any(not math.isfinite(value) for value in values):
            raise ValueError("query column contains a non-finite value")
        if operation == "sum":
            result = sum(values)
        elif not values:
            result = None
        else:
            result = sum(values) / len(values)
    matches = result == recipe.get("expected_result")
    return {"result": result, "expected_result": recipe.get("expected_result"), "matches": matches,
            "artifact_sha256": actual_hash, "status": "verified" if matches else "mismatch"}


def write_recipe(recipe: Mapping[str, Any], path: str | Path) -> None:
    """Write a readable recipe JSON file."""
    Path(path).write_text(json.dumps(recipe, sort_keys=True, indent=2) + "\n", encoding="utf-8")

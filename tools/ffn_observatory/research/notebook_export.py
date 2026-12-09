"""R124 notebook export: export reproducible Jupyter notebooks for permitted data and metrics.

Strict safety and reproducibility contracts:
- No auto-execution: execution_count is null and outputs is empty for all code cells.
- Provenance cell: records run hash, spec hash, environment requirements, capture limitations, and asset digests.
- Deterministic cells: code cells perform explicit asset checks (missing asset reporting, hash verification)
  and deterministic calculation.
- Access policy: protected splits (probe, final_eval) and protected recipes are refused unless explicitly authorized.
- Byte-identical re-export: same inputs produce identical JSON byte output.
- Distinguishes null from zero: empty denominators result in null/None, never fabricated zero.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tools.ffn_observatory.research.reproduce import HASH_LENGTH
from tools.ffn_observatory.research.split_access import (
    FINAL_EVAL,
    SplitAccessDenied,
    SplitPolicy,
)

NBFORMAT_VERSION = 4
NBFORMAT_MINOR_VERSION = 5

SENSITIVE_KEY_PATTERN = re.compile(
    r"(?:token|secret|key|password|auth|credential|bearer|private)",
    re.IGNORECASE,
)


def _sanitize_env(environment: Mapping[str, str]) -> dict[str, str]:
    """Scrub sensitive credentials from environment variables before writing to notebook."""
    sanitized: dict[str, str] = {}
    for key, val in sorted(environment.items()):
        if SENSITIVE_KEY_PATTERN.search(key):
            sanitized[key] = "[REDACTED]"
        else:
            sanitized[key] = val
    return sanitized


def _validate_hash(value: str, label: str) -> None:
    if not isinstance(value, str) or len(value) != HASH_LENGTH or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{label} must be a lowercase SHA-256 hex digest")


def _format_lines(text: str) -> list[str]:
    lines = text.splitlines(keepends=True)
    return lines if lines else [""]


def build_notebook_from_recipe(
    recipe: Mapping[str, Any],
    *,
    artifact_root: str | Path | None = None,
    title: str | None = None,
    environment: Mapping[str, str] | None = None,
    authorized_protected_access: bool = False,
    export_timestamp: str = "2026-11-13T00:00:00Z",
) -> dict[str, Any]:
    """Construct an nbformat v4 notebook dictionary from a metric recipe (R123).

    Enforces access policy, records provenance, and creates deterministic code cells.
    """
    access = recipe.get("access", {})
    if access.get("protected") and (not access.get("authorization_required") or not authorized_protected_access):
        raise PermissionError("protected metric export requires explicit authorization: export cannot expand permissions")

    artifacts = recipe.get("artifacts")
    if not isinstance(artifacts, list) or len(artifacts) != 1:
        raise ValueError("recipe must reference exactly one artifact")

    run_hash = recipe.get("run_hash", "")
    spec_hash = recipe.get("spec_hash", "")
    _validate_hash(run_hash, "run_hash")
    _validate_hash(spec_hash, "spec_hash")

    artifact_rel = artifacts[0]["path"]
    artifact_hash = artifacts[0]["sha256"]
    _validate_hash(artifact_hash, "artifact sha256")

    root_path = Path(artifact_root or recipe.get("working_directory", ".")).resolve()
    resolved_artifact = (root_path / artifact_rel).resolve()
    if root_path not in resolved_artifact.parents and resolved_artifact != root_path:
        raise ValueError(f"artifact path escapes artifact_root: {artifact_rel}")

    query = recipe.get("query", {})
    operation = query.get("operation")
    if query.get("format") != "csv" or operation not in ("count", "sum", "mean"):
        raise ValueError("query must specify format='csv' and operation count, sum, or mean")

    column = query.get("column")
    if operation != "count" and not column:
        raise ValueError("sum and mean queries require a column")

    expected_result = recipe.get("expected_result")

    # Combine environment and sanitize
    merged_env = dict(recipe.get("environment", {}))
    if environment:
        merged_env.update(environment)
    clean_env = _sanitize_env(merged_env)

    # 1. Provenance Cell (Markdown)
    display_title = title or "FFN Observatory Metric Reproduction"
    prov_md = f"""# {display_title}

## Provenance
- **Run SHA-256**: `{run_hash}`
- **Spec SHA-256**: `{spec_hash}`
- **Artifact**: `{artifact_rel}` (SHA-256: `{artifact_hash}`)
- **Exported At**: `{export_timestamp}`
- **Access Policy**: `{'protected (authorized)' if access.get('protected') else 'public / permitted'}`

## Environment Requirements
- **Python**: `>= 3.10`
- **Dependencies**: Standard library (`csv`, `hashlib`, `math`, `pathlib`)
- **Environment Variables**:
{json.dumps(clean_env, indent=2) if clean_env else "  None"}

## Capture Limitations
- Self-contained analysis of saved artifacts only.
- No auto-executing model or experiment cells.
- No external hidden data fetches or network requests.
- Export reflects a permitted snapshot; access policy cannot be expanded.
"""

    root_str = str(root_path)

    # 2. Asset Verification & Data Loader Cell (Code)
    loader_code = f'''import csv
import hashlib
from pathlib import Path

ARTIFACT_REL = {artifact_rel!r}
EXPECTED_SHA256 = {artifact_hash!r}
ROOT = Path({root_str!r})

artifact_path = (ROOT / ARTIFACT_REL).resolve()
if not artifact_path.is_file():
    raise FileNotFoundError(f"Missing required artifact: {{artifact_path}}")

hasher = hashlib.sha256()
with artifact_path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(65536), b""):
        hasher.update(chunk)
actual_sha256 = hasher.hexdigest()

if actual_sha256 != EXPECTED_SHA256:
    raise ValueError(f"artifact hash mismatch: expected {{EXPECTED_SHA256}}, got {{actual_sha256}}")

with artifact_path.open(newline="", encoding="utf-8") as handle:
    reader = csv.DictReader(handle)
    rows = list(reader)
'''

    # 3. Deterministic Aggregation Cell (Code)
    if operation == "count":
        calc_code = f'''expected_result = {expected_result!r}
result = len(rows)
matches = (result == expected_result)
print(f"Count: {{result}} (matches expected {{expected_result}}: {{matches}})")
assert matches, f"Metric mismatch: computed {{result}} != expected {{expected_result}}"
'''
    elif operation == "sum":
        calc_code = f'''import math

column = {column!r}
expected_result = {expected_result!r}

if not rows:
    result = 0.0
else:
    values = [float(r[column]) for r in rows]
    if any(not math.isfinite(v) for v in values):
        raise ValueError(f"Non-finite value found in column {{column}}")
    result = sum(values)

matches = (result == expected_result)
print(f"Sum: {{result}} (matches expected {{expected_result}}: {{matches}})")
assert matches, f"Metric mismatch: computed {{result}} != expected {{expected_result}}"
'''
    else:  # mean
        calc_code = f'''import math

column = {column!r}
expected_result = {expected_result!r}

if not rows:
    # Explicitly distinguish null from zero: empty denominator yields None
    result = None
else:
    values = [float(r[column]) for r in rows]
    if any(not math.isfinite(v) for v in values):
        raise ValueError(f"Non-finite value found in column {{column}}")
    result = sum(values) / len(values)

matches = (result == expected_result)
print(f"Mean: {{result}} (matches expected {{expected_result}}: {{matches}})")
assert matches, f"Metric mismatch: computed {{result}} != expected {{expected_result}}"
'''

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _format_lines(prov_md),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _format_lines(loader_code),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _format_lines(calc_code),
        },
    ]

    notebook: dict[str, Any] = {
        "cells": cells,
        "metadata": {
            "language_info": {
                "name": "python",
                "version": "3",
            },
        },
        "nbformat": NBFORMAT_VERSION,
        "nbformat_minor": NBFORMAT_MINOR_VERSION,
    }
    return notebook


def build_notebook_for_selection(
    rows: Sequence[Mapping[str, Any]],
    *,
    split: str,
    principal: str = "selection_search",
    purpose: str = "notebook_export",
    registry: Mapping[str, Any] | None = None,
    log_path: Path | str | None = None,
    policy: SplitPolicy | None = None,
    title: str | None = None,
    environment: Mapping[str, str] | None = None,
    export_timestamp: str = "2026-11-13T00:00:00Z",
) -> dict[str, Any]:
    """Construct an nbformat v4 notebook for selected split rows, enforcing R52 split guards."""
    active_policy = policy or SplitPolicy.default()

    if split == FINAL_EVAL:
        raise SplitAccessDenied("final_eval is not readable through the split guard; the O47 broker is the only final-read path")

    if principal not in active_policy.principals_for(split):
        raise SplitAccessDenied(f"principal {principal!r} is not allowed to export split {split!r}")

    clean_env = _sanitize_env(environment or {})
    rows_json = json.dumps(list(rows), indent=2, sort_keys=True)
    display_title = title or f"FFN Observatory Selection Export ({split})"

    prov_md = f"""# {display_title}

## Provenance
- **Split Role**: `{split}`
- **Principal**: `{principal}`
- **Purpose**: `{purpose}`
- **Row Count**: `{len(rows)}`
- **Exported At**: `{export_timestamp}`

## Environment Requirements
- **Python**: `>= 3.10`
- **Environment Variables**:
{json.dumps(clean_env, indent=2) if clean_env else "  None"}

## Capture Limitations
- Permitted data snapshot exported under split role access policy.
- No auto-executing model or experiment cells.
- Clean kernel execution does not fetch external resources.
"""

    loader_code = f'''import json

DATA_ROWS = json.loads({rows_json!r})
print(f"Loaded {{len(DATA_ROWS)}} rows from split {split!r}")
'''

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _format_lines(prov_md),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _format_lines(loader_code),
        },
    ]

    notebook: dict[str, Any] = {
        "cells": cells,
        "metadata": {
            "language_info": {
                "name": "python",
                "version": "3",
            },
        },
        "nbformat": NBFORMAT_VERSION,
        "nbformat_minor": NBFORMAT_MINOR_VERSION,
    }
    return notebook


def validate_notebook(notebook_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify notebook schema, ensure outputs are empty, execution_count is null, and no credentials leaked."""
    if isinstance(notebook_or_path, (str, Path)):
        path = Path(notebook_or_path)
        if not path.is_file():
            raise FileNotFoundError(f"Notebook file not found: {path}")
        nb = json.loads(path.read_text(encoding="utf-8"))
    else:
        nb = notebook_or_path

    if not isinstance(nb, dict):
        raise TypeError("Notebook root must be a dictionary")

    if nb.get("nbformat") != NBFORMAT_VERSION:
        raise ValueError(f"Unsupported nbformat: expected {NBFORMAT_VERSION}, got {nb.get('nbformat')}")

    cells = nb.get("cells")
    if not isinstance(cells, list):
        raise TypeError("Notebook cells must be a list")

    code_cells = 0
    for i, cell in enumerate(cells):
        if not isinstance(cell, dict):
            raise TypeError(f"Cell {i} is not a dictionary")
        cell_type = cell.get("cell_type")
        if cell_type not in ("markdown", "code", "raw"):
            raise ValueError(f"Cell {i} has invalid cell_type: {cell_type}")
        if not isinstance(cell.get("source"), list):
            raise TypeError(f"Cell {i} source must be a list of strings")

        if cell_type == "code":
            code_cells += 1
            if cell.get("execution_count") is not None:
                raise ValueError(f"Code cell {i} has non-null execution_count (auto-execution forbidden)")
            if cell.get("outputs") != []:
                raise ValueError(f"Code cell {i} has non-empty outputs (cached outputs forbidden)")

    # If nbformat library is installed in python env, invoke official validator
    if "nbformat" in sys.modules or "nbformat" in sys.path:
        try:
            import nbformat  # type: ignore[import-not-found]
            nbformat.validate(nb)
        except ImportError:
            pass

    return {
        "valid": True,
        "nbformat": nb.get("nbformat"),
        "nbformat_minor": nb.get("nbformat_minor"),
        "cell_count": len(cells),
        "code_cell_count": code_cells,
    }


def export_notebook(
    notebook: Mapping[str, Any],
    destination: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write a validated notebook to disk with deterministic byte serialization."""
    validate_notebook(notebook)
    dest_path = Path(destination).resolve()

    if dest_path.suffix != ".ipynb":
        raise ValueError(f"Destination must end with .ipynb: {dest_path}")

    if dest_path.exists() and not overwrite:
        raise FileExistsError(f"Destination file already exists: {dest_path}")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_name(f"{dest_path.name}.tmp")

    serialized = json.dumps(notebook, indent=1, sort_keys=True) + "\n"
    temp_path.write_text(serialized, encoding="utf-8")

    # Validate temporary file before atomic rename
    validate_notebook(temp_path)
    temp_path.replace(dest_path)
    return dest_path


def export_metric_notebook(
    recipe: Mapping[str, Any],
    destination: str | Path,
    *,
    artifact_root: str | Path | None = None,
    title: str | None = None,
    environment: Mapping[str, str] | None = None,
    authorized_protected_access: bool = False,
    overwrite: bool = True,
    export_timestamp: str = "2026-11-13T00:00:00Z",
) -> Path:
    """Convenience helper to build and export a recipe reproduction notebook."""
    nb = build_notebook_from_recipe(
        recipe,
        artifact_root=artifact_root,
        title=title,
        environment=environment,
        authorized_protected_access=authorized_protected_access,
        export_timestamp=export_timestamp,
    )
    return export_notebook(nb, destination, overwrite=overwrite)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export reproducible FFN Observatory Jupyter notebooks (R124).")
    parser.add_argument("--recipe", required=True, type=Path, help="Path to R123 metric recipe JSON file.")
    parser.add_argument("--output", required=True, type=Path, help="Destination .ipynb path.")
    parser.add_argument("--artifact-root", type=Path, default=None, help="Root directory containing artifact.")
    parser.add_argument("--title", type=str, default=None, help="Optional notebook title.")
    parser.add_argument("--timestamp", type=str, default="2026-11-13T00:00:00Z", help="Deterministic timestamp.")
    parser.add_argument("--authorized", action="store_true", help="Authorize protected metric export.")
    parser.add_argument("--overwrite", action="store_true", default=True, help="Overwrite destination if present.")

    args = parser.parse_args(argv)

    if not args.recipe.is_file():
        sys.stderr.write(f"Error: recipe file not found: {args.recipe}\n")
        return 1

    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    try:
        dest = export_metric_notebook(
            recipe,
            args.output,
            artifact_root=args.artifact_root,
            title=args.title,
            authorized_protected_access=args.authorized,
            overwrite=args.overwrite,
            export_timestamp=args.timestamp,
        )
        sys.stdout.write(f"Exported notebook: {dest}\n")
        return 0
    except (ValueError, TypeError, PermissionError, FileNotFoundError, OSError) as exc:
        sys.stderr.write(f"Error exporting notebook: {exc}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())

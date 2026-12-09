"""R124 notebook export tests: validation, byte-identical re-export, protected data refusal,
clean-kernel execution, null-vs-zero handling, and missing asset reporting.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools.ffn_observatory.research.notebook_export import (
    build_notebook_for_selection,
    build_notebook_from_recipe,
    export_metric_notebook,
    export_notebook,
    validate_notebook,
)
from tools.ffn_observatory.research.reproduce import create_recipe
from tools.ffn_observatory.research.split_access import SplitAccessDenied


def _digest(content: str | bytes) -> str:
    raw = content.encode("utf-8") if isinstance(content, str) else content
    return hashlib.sha256(raw).hexdigest()


def _make_toy_csv(path: Path, rows: list[dict[str, object]]) -> str:
    fieldnames = list(rows[0].keys()) if rows else ["score"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_cell(code: str, namespace: dict[str, object]) -> None:
    exec(code, namespace)  # noqa: S102


def test_notebook_export_validates_as_json_and_nbformat_schema(tmp_path: Path) -> None:
    artifact_path = tmp_path / "scores.csv"
    artifact_hash = _make_toy_csv(artifact_path, [{"score": 10.0}, {"score": 20.0}, {"score": 30.0}])

    recipe = create_recipe(
        run_hash=_digest("run-001"),
        spec_hash=_digest("spec-001"),
        artifact_path="scores.csv",
        artifact_hash=artifact_hash,
        command=["python", "-m", "tools.ffn_observatory.eval"],
        working_directory=str(tmp_path),
        environment={"PYTHONHASHSEED": "0"},
        query={"format": "csv", "operation": "mean", "column": "score"},
        expected_result=20.0,
        access={"protected": False},
    )

    nb = build_notebook_from_recipe(recipe, title="Toy Scores Experiment")
    val_report = validate_notebook(nb)
    assert val_report["valid"] is True
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] >= 4

    # Every code cell must have no outputs and execution_count null
    code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 1
    for cell in code_cells:
        assert cell["outputs"] == []
        assert cell["execution_count"] is None

    # Test direct export_notebook and validation on disk
    dest = tmp_path / "manual_export.ipynb"
    export_notebook(nb, dest)
    assert dest.is_file()
    assert validate_notebook(dest)["valid"] is True


def test_notebook_export_byte_identical_on_reexport(tmp_path: Path) -> None:
    artifact_path = tmp_path / "metrics.csv"
    artifact_hash = _make_toy_csv(artifact_path, [{"acc": 1.0}, {"acc": 0.0}, {"acc": 1.0}])

    recipe = create_recipe(
        run_hash=_digest("run-det"),
        spec_hash=_digest("spec-det"),
        artifact_path="metrics.csv",
        artifact_hash=artifact_hash,
        command=["python", "evaluate.py"],
        working_directory=str(tmp_path),
        environment={"PYTHONHASHSEED": "0"},
        query={"format": "csv", "operation": "mean", "column": "acc"},
        expected_result=2.0 / 3.0,
        access={"protected": False},
    )

    out1 = tmp_path / "export_1.ipynb"
    out2 = tmp_path / "export_2.ipynb"

    export_metric_notebook(recipe, out1, export_timestamp="2026-11-13T00:00:00Z")
    export_metric_notebook(recipe, out2, export_timestamp="2026-11-13T00:00:00Z")

    assert out1.read_bytes() == out2.read_bytes()
    assert _digest(out1.read_bytes()) == _digest(out2.read_bytes())


def test_notebook_export_refuses_protected_recipe_without_authorization(tmp_path: Path) -> None:
    artifact_path = tmp_path / "protected_metrics.csv"
    artifact_hash = _make_toy_csv(artifact_path, [{"val": 42}])

    recipe = create_recipe(
        run_hash=_digest("run-prot"),
        spec_hash=_digest("spec-prot"),
        artifact_path="protected_metrics.csv",
        artifact_hash=artifact_hash,
        command=["python", "secret_eval.py"],
        working_directory=str(tmp_path),
        environment={},
        query={"format": "csv", "operation": "count"},
        expected_result=1,
        access={"protected": True, "authorization_required": True},
    )

    dest = tmp_path / "denied.ipynb"
    with pytest.raises(PermissionError, match="authorization"):
        export_metric_notebook(recipe, dest, authorized_protected_access=False)
    assert not dest.exists()

    # With authorization granted, export succeeds
    export_metric_notebook(recipe, dest, authorized_protected_access=True)
    assert dest.is_file()


def test_notebook_export_refuses_protected_split_selection(tmp_path: Path) -> None:
    # Final eval split must be refused for all callers
    with pytest.raises(SplitAccessDenied, match="final_eval"):
        build_notebook_for_selection(
            rows=[{"id": "f1"}],
            split="final_eval",
            principal="selection_search",
        )

    # Probe split must be refused for unprivileged principals
    with pytest.raises(SplitAccessDenied, match="probe"):
        build_notebook_for_selection(
            rows=[{"id": "p1"}],
            split="probe",
            principal="selection_search",
        )

    # Permitted split (development / selection) succeeds
    nb = build_notebook_for_selection(
        rows=[{"id": "s1", "score": 5}],
        split="selection",
        principal="selection_search",
    )
    assert nb["nbformat"] == 4


def test_notebook_clean_kernel_execution_reproduces_view(tmp_path: Path) -> None:
    artifact_path = tmp_path / "values.csv"
    # Independent toy calculation: [3.0, 7.0, 11.0], mean = (3 + 7 + 11)/3 = 7.0
    artifact_hash = _make_toy_csv(artifact_path, [{"val": 3.0}, {"val": 7.0}, {"val": 11.0}])

    recipe = create_recipe(
        run_hash=_digest("run-exec"),
        spec_hash=_digest("spec-exec"),
        artifact_path="values.csv",
        artifact_hash=artifact_hash,
        command=["run_calc"],
        working_directory=str(tmp_path),
        environment={},
        query={"format": "csv", "operation": "mean", "column": "val"},
        expected_result=7.0,
        access={"protected": False},
    )

    nb_file = tmp_path / "notebook.ipynb"
    export_metric_notebook(recipe, nb_file, artifact_root=tmp_path)

    # Execute all code cells sequentially in an isolated namespace (simulating clean kernel)
    nb_data = json.loads(nb_file.read_text(encoding="utf-8"))
    clean_namespace: dict[str, object] = {"__file__": str(nb_file)}

    for cell in nb_data["cells"]:
        if cell["cell_type"] == "code":
            _run_cell("".join(cell["source"]), clean_namespace)

    assert clean_namespace.get("result") == 7.0
    assert clean_namespace.get("matches") is True


def test_null_versus_zero_handling(tmp_path: Path) -> None:
    # Case A: Real zero values. Mean of [0.0, 0.0] must be exactly 0.0, NOT None / null.
    zero_path = tmp_path / "zeros.csv"
    zero_hash = _make_toy_csv(zero_path, [{"val": 0.0}, {"val": 0.0}])
    recipe_zero = create_recipe(
        run_hash=_digest("run-z"),
        spec_hash=_digest("spec-z"),
        artifact_path="zeros.csv",
        artifact_hash=zero_hash,
        command=["calc"],
        working_directory=str(tmp_path),
        environment={},
        query={"format": "csv", "operation": "mean", "column": "val"},
        expected_result=0.0,
        access={"protected": False},
    )
    nb_zero = build_notebook_from_recipe(recipe_zero, artifact_root=tmp_path)
    ns_zero: dict[str, object] = {}
    for cell in nb_zero["cells"]:
        if cell["cell_type"] == "code":
            _run_cell("".join(cell["source"]), ns_zero)
    assert ns_zero.get("result") == 0.0
    assert ns_zero.get("result") is not None
    assert ns_zero.get("matches") is True

    # Case B: Empty dataset. Mean of empty dataset must be None (null), NOT 0.0.
    empty_path = tmp_path / "empty.csv"
    empty_hash = _make_toy_csv(empty_path, [])
    recipe_empty = create_recipe(
        run_hash=_digest("run-empty"),
        spec_hash=_digest("spec-empty"),
        artifact_path="empty.csv",
        artifact_hash=empty_hash,
        command=["calc"],
        working_directory=str(tmp_path),
        environment={},
        query={"format": "csv", "operation": "mean", "column": "score"},
        expected_result=None,
        access={"protected": False},
    )
    nb_empty = build_notebook_from_recipe(recipe_empty, artifact_root=tmp_path)
    ns_empty: dict[str, object] = {}
    for cell in nb_empty["cells"]:
        if cell["cell_type"] == "code":
            _run_cell("".join(cell["source"]), ns_empty)
    assert ns_empty.get("result") is None
    assert ns_empty.get("result") != 0.0
    assert ns_empty.get("matches") is True


def test_adversarial_missing_asset_reported_explicitly(tmp_path: Path) -> None:
    recipe = create_recipe(
        run_hash=_digest("run-miss"),
        spec_hash=_digest("spec-miss"),
        artifact_path="missing_file.csv",
        artifact_hash="a" * 64,
        command=["calc"],
        working_directory=str(tmp_path),
        environment={},
        query={"format": "csv", "operation": "count"},
        expected_result=0,
        access={"protected": False},
    )

    nb = build_notebook_from_recipe(recipe, artifact_root=tmp_path)
    ns: dict[str, object] = {}
    with pytest.raises(FileNotFoundError, match="missing_file.csv"):
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                _run_cell("".join(cell["source"]), ns)


def test_adversarial_tampered_asset_hash_mismatch(tmp_path: Path) -> None:
    csv_path = tmp_path / "tamper.csv"
    _make_toy_csv(csv_path, [{"val": 10}])

    recipe = create_recipe(
        run_hash=_digest("run-tamp"),
        spec_hash=_digest("spec-tamp"),
        artifact_path="tamper.csv",
        artifact_hash="f" * 64,  # Intentionally incorrect digest
        command=["calc"],
        working_directory=str(tmp_path),
        environment={},
        query={"format": "csv", "operation": "count"},
        expected_result=1,
        access={"protected": False},
    )

    nb = build_notebook_from_recipe(recipe, artifact_root=tmp_path)
    ns: dict[str, object] = {}
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                _run_cell("".join(cell["source"]), ns)


def test_adversarial_path_traversal_refused(tmp_path: Path) -> None:
    # Path escaping root must be rejected during recipe/notebook export
    with pytest.raises(ValueError, match="escapes"):
        recipe = {
            "schema_version": 1,
            "run_hash": "a" * 64,
            "spec_hash": "b" * 64,
            "artifacts": [{"path": "../../etc/passwd", "sha256": "c" * 64}],
            "command": ["cat"],
            "working_directory": ".",
            "environment": {},
            "query": {"format": "csv", "operation": "count"},
            "expected_result": 0,
            "access": {"protected": False, "authorization_required": False},
        }
        build_notebook_from_recipe(recipe, artifact_root=tmp_path)


def test_adversarial_credential_sanitization(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    csv_hash = _make_toy_csv(csv_path, [{"x": 1}])

    recipe = create_recipe(
        run_hash=_digest("run-cred"),
        spec_hash=_digest("spec-cred"),
        artifact_path="data.csv",
        artifact_hash=csv_hash,
        command=["eval"],
        working_directory=str(tmp_path),
        environment={"AWS_SECRET_ACCESS_KEY": "AKIASECRET123", "SAFE_VAR": "1"},
        query={"format": "csv", "operation": "count"},
        expected_result=1,
        access={"protected": False},
    )

    nb = build_notebook_from_recipe(recipe, artifact_root=tmp_path)
    nb_json = json.dumps(nb)

    # Secret keys must be scrubbed / redacted
    assert "AKIASECRET123" not in nb_json
    assert "[REDACTED]" in nb_json


def test_cli_export_end_to_end(tmp_path: Path) -> None:
    artifact_path = tmp_path / "cli_data.csv"
    artifact_hash = _make_toy_csv(artifact_path, [{"val": 5.0}, {"val": 15.0}])

    recipe = create_recipe(
        run_hash=_digest("run-cli"),
        spec_hash=_digest("spec-cli"),
        artifact_path="cli_data.csv",
        artifact_hash=artifact_hash,
        command=["eval"],
        working_directory=str(tmp_path),
        environment={},
        query={"format": "csv", "operation": "mean", "column": "val"},
        expected_result=10.0,
        access={"protected": False},
    )

    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    output_nb = tmp_path / "exported_cli.ipynb"

    cmd = [
        sys.executable,
        "-m",
        "tools.ffn_observatory.research.notebook_export",
        "--recipe",
        str(recipe_path),
        "--output",
        str(output_nb),
        "--artifact-root",
        str(tmp_path),
        "--timestamp",
        "2026-11-13T00:00:00Z",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert res.returncode == 0
    assert output_nb.is_file()

    nb_data = json.loads(output_nb.read_text(encoding="utf-8"))
    assert nb_data["nbformat"] == 4
    for cell in nb_data["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None

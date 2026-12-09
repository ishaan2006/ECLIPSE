"""F12 schema reference drift guard.

docs/ffn_observatory/SCHEMA_REFERENCE.md is compared with what the code actually writes: SQLite tables and columns (from
PRAGMA table_info on a real offline run), manifest keys (top level, input, provenance), and bundle investigation keys.
Every real name must be documented, and every documented non-conditional name must exist. Rows whose notes say
"conditional" may be absent from a completed run.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pytest

from tools.ffn_observatory.__main__ import main as observatory_main
from tools.ffn_observatory.quickstart_fixture import write_fixture
from tools.ffn_observatory.runner import collect_stage3_run
from tools.ffn_observatory.storage import DATABASE_FILE_NAME, MANIFEST_FILE_NAME

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DOCUMENT = REPOSITORY_ROOT / "docs" / "ffn_observatory" / "SCHEMA_REFERENCE.md"
PRIVACY_DOCUMENT = REPOSITORY_ROOT / "docs" / "ffn_observatory" / "PRIVACY_AND_STORAGE.md"
QUICKSTART_DOCUMENT = REPOSITORY_ROOT / "docs" / "ffn_observatory" / "QUICKSTART.md"
FIXTURE_SAMPLE_IDENTIFIERS = ("alpha", "beta", "gamma")


def _section_rows(document: str, heading: str) -> dict[str, str]:
    """Map each backticked first-column name under `heading` to its row text, until the next heading."""
    lines = document.splitlines()
    start = lines.index(heading)
    rows: dict[str, str] = {}
    for line in lines[start + 1:]:
        if line.startswith("#"):
            break
        match = re.match(r"^\| `([^`]+)` \|", line)
        if match:
            rows[match.group(1)] = line
    if not rows:
        raise AssertionError(f"no documented rows under heading {heading!r}")
    return rows


def _documented_sqlite_tables(document: str) -> dict[str, dict[str, str]]:
    headings = re.findall(r"^### SQLite table `([^`]+)`$", document, re.MULTILINE)
    return {name: _section_rows(document, f"### SQLite table `{name}`") for name in headings}


def _real_sqlite_schema(database: Path) -> dict[str, list[str]]:
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        tables = [row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        return {table: [row[1] for row in connection.execute(f"PRAGMA table_info({table})")] for table in tables}
    finally:
        connection.close()


def _is_conditional(row_text: str) -> bool:
    return "onditional" in row_text  # matches "Conditional" and "conditional"


@pytest.fixture(scope="module")
def offline_run(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("schema-doc")
    fixture = write_fixture(root / "fixture")
    assert fixture["label"] == "[host]"
    run_directory = root / "run"
    summary = collect_stage3_run(
        config_path=root / "fixture" / "config.json",
        checkpoint_path=root / "fixture" / "state_a.pt",
        input_path=root / "fixture" / "records.jsonl",
        output_directory=run_directory,
        batch_size=2,
        repository_root=REPOSITORY_ROOT,
        input_provenance=root / "fixture" / "input_provenance.json",
    )
    assert summary.status == "completed"
    return run_directory


def test_documented_sqlite_tables_and_columns_match_the_real_schema(offline_run) -> None:
    document = SCHEMA_DOCUMENT.read_text(encoding="utf-8")
    real = _real_sqlite_schema(offline_run / DATABASE_FILE_NAME)
    documented = _documented_sqlite_tables(document)
    assert set(documented) == set(real), (
        f"tables missing from the doc: {sorted(set(real) - set(documented))}; "
        f"tables documented but absent: {sorted(set(documented) - set(real))}"
    )
    for table, real_columns in real.items():
        documented_columns = set(documented[table])
        assert set(real_columns) == documented_columns, (
            f"{table}: real-only columns {sorted(set(real_columns) - documented_columns)}; "
            f"documented-only columns {sorted(documented_columns - set(real_columns))}"
        )


def test_sqlite_column_rows_name_the_real_type_and_nullability(offline_run) -> None:
    """The doc's Type and Null cells must agree with the real declarations (primary-key columns are NOT NULL)."""
    document = SCHEMA_DOCUMENT.read_text(encoding="utf-8")
    documented = _documented_sqlite_tables(document)
    connection = sqlite3.connect(f"file:{offline_run / DATABASE_FILE_NAME}?mode=ro", uri=True)
    try:
        for table, rows in documented.items():
            for _cid, name, declared_type, not_null, _default, primary_key in connection.execute(
                    f"PRAGMA table_info({table})"):
                cells = [cell.strip() for cell in rows[name].split("|")]
                type_cell, null_cell = cells[2], cells[3]
                assert type_cell.startswith(declared_type), f"{table}.{name}: doc type {type_cell!r} vs {declared_type}"
                documented_not_null = null_cell.startswith("not null")
                assert documented_not_null == bool(not_null or primary_key), (
                    f"{table}.{name}: doc says {null_cell!r}, real notnull={not_null} pk={primary_key}")
    finally:
        connection.close()


def test_documented_manifest_keys_match_the_real_manifest(offline_run) -> None:
    document = SCHEMA_DOCUMENT.read_text(encoding="utf-8")
    manifest = json.loads((offline_run / MANIFEST_FILE_NAME).read_text(encoding="utf-8"))
    sections = {
        "### 2.1 Top-level keys": manifest,
        "### 2.2 `input` keys": manifest["input"],
        "### 2.3 `provenance` keys": manifest["provenance"],
    }
    for heading, real_object in sections.items():
        rows = _section_rows(document, heading)
        real_keys = set(real_object)
        documented_keys = set(rows)
        assert real_keys <= documented_keys, f"{heading}: real keys undocumented: {sorted(real_keys - documented_keys)}"
        required_documented = {key for key, row in rows.items() if not _is_conditional(row)}
        assert required_documented <= real_keys, (
            f"{heading}: documented keys absent from the real manifest: {sorted(required_documented - real_keys)}"
        )
        for key, row in rows.items():
            if key in real_keys:
                continue
            assert _is_conditional(row), f"{heading}: {key} is absent from the run but not marked conditional"


def test_documented_bundle_investigation_keys_match_a_real_bundle(offline_run, tmp_path) -> None:
    document = SCHEMA_DOCUMENT.read_text(encoding="utf-8")
    bundle_directory = tmp_path / "bundle-dir"
    assert observatory_main(["bundle", "create", "--run", str(offline_run), "--output", str(bundle_directory)]) == 0
    investigation = json.loads((bundle_directory / "investigation.json").read_text(encoding="utf-8"))
    rows = _section_rows(document, "### Bundle `investigation.json` keys")
    assert set(investigation) == set(rows), (
        f"real-only: {sorted(set(investigation) - set(rows))}; documented-only: {sorted(set(rows) - set(investigation))}"
    )
    assert investigation["schema_version"] == 1


def test_schema_doc_states_the_real_version_and_bundle_file_names(offline_run) -> None:
    document = SCHEMA_DOCUMENT.read_text(encoding="utf-8")
    manifest = json.loads((offline_run / MANIFEST_FILE_NAME).read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert "SCHEMA_VERSION = 1" in document and "schema_version 1" in document
    for name in ("investigation.json", "README.md", "checksums.json", "stats.sqlite", "manifest.json"):
        assert name in document, f"{name} is not documented"


def test_run_files_contain_no_sample_identifiers(offline_run) -> None:
    """Privacy: sample identifiers are hashed into the batch checksum, never written as values."""
    for path in offline_run.iterdir():
        if path.is_file():
            content = path.read_bytes()
            for identifier in FIXTURE_SAMPLE_IDENTIFIERS:
                assert identifier.encode() not in content, f"{identifier!r} found in {path.name}"


def test_privacy_and_quickstart_link_to_the_new_documents() -> None:
    quickstart = QUICKSTART_DOCUMENT.read_text(encoding="utf-8")
    assert "SCHEMA_REFERENCE.md" in quickstart
    assert "PRIVACY_AND_STORAGE.md" in quickstart
    assert "TROUBLESHOOTING.md" in quickstart
    privacy = PRIVACY_DOCUMENT.read_text(encoding="utf-8")
    assert "Token IDs" in privacy and "Model weights" in privacy


def test_negative_drift_is_detected_for_a_misspelled_documented_column(offline_run) -> None:
    """Negative case: renaming a documented column must be reported as real-only and documented-only drift."""
    document = SCHEMA_DOCUMENT.read_text(encoding="utf-8")
    drifted = document.replace("| `zero_count` | INTEGER |", "| `zero_count_typo` | INTEGER |", 1)
    assert drifted != document
    real_columns = set(_real_sqlite_schema(offline_run / DATABASE_FILE_NAME)["neuron_stats"])
    documented_columns = set(_documented_sqlite_tables(drifted)["neuron_stats"])
    assert real_columns - documented_columns == {"zero_count"}
    assert documented_columns - real_columns == {"zero_count_typo"}

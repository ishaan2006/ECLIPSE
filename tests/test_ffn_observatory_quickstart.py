"""F12: the offline quickstart in docs/ffn_observatory/QUICKSTART.md is an executable contract.

The fenced blocks marked ```sh quickstart-offline are extracted from the document and run verbatim, in order, with
bash, from the repository root. Only OUT_ROOT (an environment variable the document itself defines) points at a
temporary directory. Each block must exit 0 and print each of its "# expect:" substrings. If someone edits a documented
command into something that no longer works, this test fails.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import zipfile
from pathlib import Path

import pytest

from tools.ffn_observatory.quickstart_fixture import write_fixture

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
QUICKSTART_DOCUMENT = REPOSITORY_ROOT / "docs" / "ffn_observatory" / "QUICKSTART.md"
OFFLINE_BLOCK = re.compile(r"```sh quickstart-offline\n(.*?)```", re.DOTALL)

REQUIRED_STEP_NAMES_IN_ORDER = (
    "environment check",
    "offline fixture",
    "collect run A",
    "persist check",
    "verify run A",
    "inspect one bank",
    "serve, query, stop",
    "collect run B",
    "compare run A and run B",
    "export CSV",
    "bundle create, validate, unpack",
    "verify after reopen",
)


@dataclasses.dataclass(frozen=True)
class DocumentedStep:
    name: str
    script: str
    expectations: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class StepResult:
    name: str
    returncode: int
    stdout: str
    stderr: str
    missing_expectations: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.returncode == 0 and not self.missing_expectations


def parse_offline_steps(document_text: str) -> list[DocumentedStep]:
    steps = []
    for block_index, match in enumerate(OFFLINE_BLOCK.finditer(document_text), start=1):
        script = match.group(1)
        name_lines = [line[len("# step:"):].strip() for line in script.splitlines() if line.startswith("# step:")]
        expectations = tuple(
            line[len("# expect:"):].strip() for line in script.splitlines() if line.startswith("# expect:")
        )
        if len(name_lines) != 1 or not expectations:
            raise ValueError(f"offline block {block_index} needs exactly one '# step:' line and one or more '# expect:'")
        steps.append(DocumentedStep(name=name_lines[0], script=script, expectations=expectations))
    return steps


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_socket:
        probe_socket.bind(("127.0.0.1", 0))
        return int(probe_socket.getsockname()[1])


def run_documented_steps(steps: list[DocumentedStep], output_root: Path, *, stop_at_first_failure: bool = False) -> list[StepResult]:
    results = []
    environment = dict(os.environ, OUT_ROOT=str(output_root))
    if "PORT" not in environment:
        environment["PORT"] = str(_find_free_port())
    for step in steps:
        completed = subprocess.run(
            ["bash", "-c", step.script],
            cwd=REPOSITORY_ROOT, env=environment, capture_output=True, text=True, check=False, timeout=300,
        )
        missing = tuple(text for text in step.expectations if text not in completed.stdout)
        result = StepResult(step.name, completed.returncode, completed.stdout, completed.stderr, missing)
        results.append(result)
        if stop_at_first_failure and not result.passed:
            break
    return results


@pytest.fixture(scope="module")
def offline_walkthrough(tmp_path_factory) -> tuple[Path, list[StepResult]]:
    """Run the documented offline walkthrough once; the tests below reuse its output to stay under the time budget."""
    output_root = tmp_path_factory.mktemp("quickstart") / "quickstart-offline"
    steps = parse_offline_steps(QUICKSTART_DOCUMENT.read_text(encoding="utf-8"))
    return output_root, run_documented_steps(steps, output_root)


def _describe_failures(results: list[StepResult]) -> str:
    lines = []
    for result in results:
        if not result.passed:
            lines.append(
                f"step {result.name!r}: exit={result.returncode} missing={list(result.missing_expectations)}\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )
    return "\n".join(lines) or "(no failures)"


def test_offline_walkthrough_has_every_required_step_in_order() -> None:
    steps = parse_offline_steps(QUICKSTART_DOCUMENT.read_text(encoding="utf-8"))
    names = [step.name for step in steps]
    positions = []
    for required in REQUIRED_STEP_NAMES_IN_ORDER:
        matches = [index for index, name in enumerate(names) if required in name]
        assert matches, f"no documented offline step covers {required!r}; steps are {names}"
        positions.append(matches[0])
    assert positions == sorted(positions), f"required steps out of order: {names}"


def test_documented_offline_walkthrough_runs_verbatim_and_every_expectation_holds(offline_walkthrough) -> None:
    output_root, results = offline_walkthrough
    expected_count = len(parse_offline_steps(QUICKSTART_DOCUMENT.read_text(encoding="utf-8")))
    assert len(results) == expected_count
    assert all(result.passed for result in results), _describe_failures(results)
    assert json.loads((output_root / "run-a" / "manifest.json").read_text(encoding="utf-8"))["result_label"] == "[host]"
    assert (output_root / "neurons-a.csv").is_file()


def test_corrupted_copy_of_the_document_fails_at_the_edited_command(tmp_path) -> None:
    """Negative case: a documented command edited into a broken adapter name must fail, and later steps must not run."""
    text = QUICKSTART_DOCUMENT.read_text(encoding="utf-8")
    corrupted = text.replace("--adapter stage3-sequence", "--adapter stage3-sequnce", 1)
    assert corrupted != text
    steps = parse_offline_steps(corrupted)
    collect_step = next(step for step in steps if step.name == "collect run A")
    verify_step = next(step for step in steps if step.name == "verify run A")
    results = run_documented_steps([collect_step, verify_step], tmp_path / "corrupted-root", stop_at_first_failure=True)
    assert len(results) == 1, "the step after a failed step must not run"
    failed = results[0]
    assert not failed.passed
    assert failed.name == "collect run A"
    assert failed.returncode == 2
    assert "invalid choice" in failed.stderr


def test_corrupted_expectation_is_reported_as_missing_output(offline_walkthrough) -> None:
    """Negative case: a stale expected key output is detected even when the command itself succeeds."""
    output_root, _ = offline_walkthrough
    text = QUICKSTART_DOCUMENT.read_text(encoding="utf-8")
    corrupted = text.replace("# expect: exported rows=56 format=csv", "# expect: exported rows=57 format=csv", 1)
    export_step = next(step for step in parse_offline_steps(corrupted) if step.name == "export CSV")
    check_root = output_root.parent / "expectation-check"
    shutil.copytree(output_root / "run-a", check_root / "run-a")
    results = run_documented_steps([export_step], check_root)
    assert results[0].returncode == 0
    assert results[0].missing_expectations == ("exported rows=57 format=csv",)
    assert not results[0].passed


def test_fixture_is_deterministic_and_refuses_an_existing_directory(tmp_path) -> None:
    first = write_fixture(tmp_path / "first")
    second = write_fixture(tmp_path / "second")
    assert first["files"] == second["files"], "same seeds must give identical files"
    for name in first["files"]:
        assert hashlib.sha256((tmp_path / "first" / name).read_bytes()).hexdigest() == first["files"][name]["sha256"]
    with pytest.raises(FileExistsError):
        write_fixture(tmp_path / "first")


def test_tampered_bundle_fails_validation_and_unpack_refuses_it(offline_walkthrough, tmp_path) -> None:
    """Adversarial case for the bundle CLI: one changed byte in a bundled database must fail checksum validation."""
    output_root, _ = offline_walkthrough
    bundle_path = tmp_path / "bundle-tampered.zip"
    environment = dict(os.environ, PYTHONPATH=str(REPOSITORY_ROOT))
    created = subprocess.run(
        [".venv/bin/python", "-m", "tools.ffn_observatory", "bundle", "create",
         "--run", str(output_root / "run-a"), "--output", str(bundle_path)],
        cwd=REPOSITORY_ROOT, env=environment, capture_output=True, text=True, check=False,
    )
    assert created.returncode == 0, created.stderr
    rewritten = tmp_path / "tampered.zip"
    with zipfile.ZipFile(bundle_path) as source, zipfile.ZipFile(rewritten, "w") as target:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename == "run/stats.sqlite":
                data = data[:-1] + bytes([data[-1] ^ 0xFF])
            target.writestr(info.filename, data)
    validated = subprocess.run(
        [".venv/bin/python", "-m", "tools.ffn_observatory", "bundle", "validate", "--bundle", str(rewritten)],
        cwd=REPOSITORY_ROOT, env=environment, capture_output=True, text=True, check=False,
    )
    assert validated.returncode == 2
    assert "checksum mismatch: run/stats.sqlite" in validated.stderr
    unpacked = subprocess.run(
        [".venv/bin/python", "-m", "tools.ffn_observatory", "bundle", "unpack",
         "--bundle", str(rewritten), "--destination", str(tmp_path / "must-not-exist")],
        cwd=REPOSITORY_ROOT, env=environment, capture_output=True, text=True, check=False,
    )
    assert unpacked.returncode == 2
    assert not (tmp_path / "must-not-exist").exists()


def test_serve_on_a_port_in_use_fails_with_a_clear_message(offline_walkthrough) -> None:
    """Negative case (troubleshooting: port in use): the server must exit 2 with the port named, not hang or serve."""
    output_root, _ = offline_walkthrough
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        busy_port = occupied.getsockname()[1]
        completed = subprocess.run(
            [".venv/bin/python", "-m", "tools.ffn_observatory", "serve",
             "--run", str(output_root / "run-a"), "--port", str(busy_port)],
            cwd=REPOSITORY_ROOT, env=dict(os.environ, PYTHONPATH=str(REPOSITORY_ROOT)),
            capture_output=True, text=True, check=False, timeout=60,
        )
    assert completed.returncode == 2
    assert f"127.0.0.1:{busy_port}" in completed.stderr
    assert "choose another --port" in completed.stderr

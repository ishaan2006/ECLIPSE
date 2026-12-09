"""O48 / R48 hypothesis stamping as a command: acceptance test (written before the CLI).

Spec R48 gate: missing, untracked, or modified hypotheses block execution; a valid committed hypothesis is accepted;
later modifications cannot alter existing result provenance. A committed hypothesis must state a prediction, a
falsifying numeric kill criterion, a baseline, a split and decode mode, and the planned change.
Exit status: 0 accepted, 1 blocked (absent, uncommitted, changed, or incomplete), 2 invalid use.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
COMPLETE = """# Hypothesis: example

## Planned change
Edit one scalar in the output head.

## Prediction
Selection b - c is at least 5 with one-sided p below 0.1.

## Kill criterion
If b - c is below 5, close the candidate. Numeric gate: 5.

## Baseline
Incumbent checkpoint, shipped decode mode.

## Split and mode
133 selection rows, shipped decode mode, no protected split read.
"""


def _git(repository: Path, *arguments: str) -> None:
    subprocess.run(["git", "-C", str(repository), "-c", "user.name=Ishaan Dixit",
                    "-c", "user.email=62216777+ishaan2006@users.noreply.github.com", *arguments],
                   check=True, capture_output=True)


def _cli(*arguments: str) -> subprocess.CompletedProcess:
    environment = dict(os.environ, PYTHONPATH=str(REPOSITORY_ROOT))
    return subprocess.run([sys.executable, "-m", "tools.ffn_observatory.research.hypothesis_cli", *arguments],
                          cwd=REPOSITORY_ROOT, env=environment, capture_output=True, text=True, check=False)


def _repo(tmp_path: Path) -> Path:
    repository = tmp_path / "repo"
    repository.mkdir()
    _git(repository, "init", "-q")
    _git(repository, "commit", "-q", "--allow-empty", "-m", "base")
    return repository


def test_absent_hypothesis_is_blocked(tmp_path) -> None:
    repository = _repo(tmp_path)
    result = _cli("check", "--repo", str(repository), "--hypothesis", "hypothesis.md")
    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "absent"


def test_uncommitted_hypothesis_is_blocked(tmp_path) -> None:
    repository = _repo(tmp_path)
    (repository / "hypothesis.md").write_text(COMPLETE)
    result = _cli("check", "--repo", str(repository), "--hypothesis", "hypothesis.md")
    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "uncommitted"


def test_modified_after_commit_is_blocked(tmp_path) -> None:
    repository = _repo(tmp_path)
    (repository / "hypothesis.md").write_text(COMPLETE)
    _git(repository, "add", "hypothesis.md")
    _git(repository, "commit", "-q", "-m", "hypothesis")
    (repository / "hypothesis.md").write_text(COMPLETE + "\nedited after commit\n")
    result = _cli("check", "--repo", str(repository), "--hypothesis", "hypothesis.md")
    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "changed"


def test_incomplete_committed_hypothesis_is_blocked_with_the_missing_sections(tmp_path) -> None:
    repository = _repo(tmp_path)
    incomplete = COMPLETE.replace("## Kill criterion\nIf b - c is below 5, close the candidate. Numeric gate: 5.\n", "")
    (repository / "hypothesis.md").write_text(incomplete)
    _git(repository, "add", "hypothesis.md")
    _git(repository, "commit", "-q", "-m", "hypothesis")
    result = _cli("check", "--repo", str(repository), "--hypothesis", "hypothesis.md")
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["status"] == "incomplete"
    assert "kill criterion" in report["missing_sections"]


def test_valid_committed_hypothesis_is_accepted_and_stamped_once(tmp_path) -> None:
    repository = _repo(tmp_path)
    (repository / "hypothesis.md").write_text(COMPLETE)
    _git(repository, "add", "hypothesis.md")
    _git(repository, "commit", "-q", "-m", "hypothesis")
    stamp_path = tmp_path / "stamp.json"
    result = _cli("stamp", "--repo", str(repository), "--hypothesis", "hypothesis.md", "--output", str(stamp_path))
    assert result.returncode == 0, result.stderr
    stamp = json.loads(stamp_path.read_text())
    assert stamp["status"] == "committed-matching"
    assert len(stamp["commit"]) == 40 and len(stamp["hypothesis_blob_sha"]) == 40
    assert len(stamp["content_sha256"]) == 64

    (repository / "hypothesis.md").write_text(COMPLETE + "\nlater edit\n")
    again = _cli("stamp", "--repo", str(repository), "--hypothesis", "hypothesis.md", "--output", str(stamp_path))
    assert again.returncode == 1
    assert json.loads(stamp_path.read_text()) == stamp  # the existing provenance is unchanged


def test_stamp_refuses_to_overwrite_an_existing_record(tmp_path) -> None:
    repository = _repo(tmp_path)
    (repository / "hypothesis.md").write_text(COMPLETE)
    _git(repository, "add", "hypothesis.md")
    _git(repository, "commit", "-q", "-m", "hypothesis")
    stamp_path = tmp_path / "stamp.json"
    stamp_path.write_text("{}")
    result = _cli("stamp", "--repo", str(repository), "--hypothesis", "hypothesis.md", "--output", str(stamp_path))
    assert result.returncode == 2
    assert stamp_path.read_text() == "{}"


def test_path_outside_the_repository_is_invalid_use(tmp_path) -> None:
    repository = _repo(tmp_path)
    result = _cli("check", "--repo", str(repository), "--hypothesis", "../outside.md")
    assert result.returncode == 2

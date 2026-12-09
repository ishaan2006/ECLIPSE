"""Hypothesis stamping (R48): real experiments require a committed hypothesis whose bytes match its commit.

Status values (state register section 18, hypothesis/evidence):
- absent: the hypothesis file does not exist in the working tree.
- uncommitted: the file exists but is not in HEAD's tree.
- changed: the file is committed but its working-tree bytes differ from the committed blob.
- committed-matching: the working-tree bytes equal the committed blob in HEAD.

Checks run immediately before launch. Results should record the commit and blob hashes they were checked against.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

ABSENT = "absent"
UNCOMMITTED = "uncommitted"
CHANGED = "changed"
COMMITTED_MATCHING = "committed-matching"


class HypothesisNotCommittedError(RuntimeError):
    """A real experiment was requested without a committed, matching hypothesis."""


@dataclass(frozen=True)
class HypothesisStamp:
    status: str
    relative_path: str
    head_commit: str | None
    committed_blob_sha: str | None
    working_blob_sha: str | None


def _git(repository_root: Path, arguments: list[str]) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository_root), *arguments],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"git {' '.join(arguments)} failed: {completed.stderr.strip()}")
    return completed.stdout.strip()


def check_hypothesis_stamp(repository_root: Path, relative_path: str) -> HypothesisStamp:
    repository_root = Path(repository_root)
    absolute_path = repository_root / relative_path
    if relative_path.startswith("/") or ".." in Path(relative_path).parts:
        raise ValueError(f"hypothesis path must be repository-relative: {relative_path!r}")
    head_commit = _git(repository_root, ["rev-parse", "HEAD"])
    if not absolute_path.is_file():
        return HypothesisStamp(ABSENT, relative_path, head_commit, None, None)
    working_blob_sha = _git(repository_root, ["hash-object", "--", relative_path])
    tree_entry = _git(repository_root, ["ls-tree", "HEAD", "--", relative_path])
    if not tree_entry:
        return HypothesisStamp(UNCOMMITTED, relative_path, head_commit, None, working_blob_sha)
    committed_blob_sha = tree_entry.split()[2]
    status = COMMITTED_MATCHING if committed_blob_sha == working_blob_sha else CHANGED
    return HypothesisStamp(status, relative_path, head_commit, committed_blob_sha, working_blob_sha)


def require_committed_hypothesis(repository_root: Path, relative_path: str) -> HypothesisStamp:
    """Raise unless the hypothesis is committed and matches its working-tree bytes."""
    stamp = check_hypothesis_stamp(repository_root, relative_path)
    if stamp.status != COMMITTED_MATCHING:
        raise HypothesisNotCommittedError(
            f"hypothesis {relative_path} is {stamp.status}; commit it unchanged before running a real experiment"
        )
    return stamp

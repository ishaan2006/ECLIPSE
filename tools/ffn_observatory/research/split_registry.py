"""Split registry for F52: the frozen probe split and its tamper check.

freeze_probe_split copies a candidate probe file into a frozen directory, with a manifest that records the file's SHA-256,
the owner's overlap count (must be 0), and the owner's overlap report text (counts only). probe_registry returns the
registry dict the access guard reads. Its status is "frozen" only when the manifest says frozen AND the file still hashes
to the manifest value; otherwise "draft", and the guard refuses every read.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

PROBE_FILE_NAME = "probes.jsonl"
MANIFEST_FILE_NAME = "manifest.json"


def freeze_probe_split(*, candidate_path: Path, frozen_directory: Path, overlap_count: int, overlap_report: str) -> dict:
    if overlap_count != 0:
        raise ValueError("a probe split can be frozen only with zero owner-reported eval overlap")
    frozen_directory = Path(frozen_directory)
    if frozen_directory.exists():
        raise FileExistsError(f"refusing to overwrite the frozen split at {frozen_directory}")
    frozen_directory.mkdir(parents=True)
    target = frozen_directory / PROBE_FILE_NAME
    shutil.copyfile(candidate_path, target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest = {
        "split": "probe",
        "frozen": True,
        "file_sha256": digest,
        "row_count": sum(1 for line in target.read_text(encoding="utf-8").splitlines() if line.strip()),
        "owner_overlap_count": overlap_count,
        "owner_overlap_report": overlap_report,
        "frozen_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_candidate": str(candidate_path),
        "source_candidate_sha256": hashlib.sha256(Path(candidate_path).read_bytes()).hexdigest(),
    }
    (frozen_directory / MANIFEST_FILE_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                                       encoding="utf-8")
    return manifest


def probe_registry(frozen_directory: Path) -> dict:
    """Registry for the access guard. Recomputes the hash now, so a changed file is never read as frozen."""
    frozen_directory = Path(frozen_directory)
    manifest_path = frozen_directory / MANIFEST_FILE_NAME
    probe_path = frozen_directory / PROBE_FILE_NAME
    status = "draft"
    if manifest_path.is_file() and probe_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("frozen") is True and hashlib.sha256(probe_path.read_bytes()).hexdigest() == manifest["file_sha256"]:
            status = "frozen"
    digest = hashlib.sha256(probe_path.read_bytes()).hexdigest() if probe_path.is_file() else None
    return {"probe": {"path": probe_path, "status": status, "sha256": digest}}

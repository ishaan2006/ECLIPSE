"""Generate machine-readable artifact inventory with SHA256 checksums for Category 1 & 2 campaign."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

CAMPAIGN_ID = "cat12_20261114_110715_1d28eb43"
EXP_DIR = Path("experiments/category12") / CAMPAIGN_ID
BUILD_DIR = Path("build/category12") / CAMPAIGN_ID


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    summaries = {}
    for p in sorted((EXP_DIR / "summaries").glob("*.md")):
        summaries[p.stem] = {
            "path": str(p),
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }

    hypotheses = {}
    for p in sorted((EXP_DIR / "hypotheses").glob("*.md")):
        hypotheses[p.stem] = {
            "path": str(p),
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }

    audits = {}
    for p in sorted((EXP_DIR / "audits").glob("*.md")):
        audits[p.stem] = {
            "path": str(p),
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }

    runs = {}
    for p in sorted((BUILD_DIR / "runs").iterdir()):
        if p.is_dir():
            run_files = []
            for rf in p.glob("**/*"):
                if rf.is_file():
                    run_files.append({
                        "file": rf.name,
                        "relpath": str(rf.relative_to(BUILD_DIR)),
                        "bytes": rf.stat().st_size,
                        "sha256": sha256_file(rf),
                    })
            runs[p.name] = {
                "path": str(p),
                "file_count": len(run_files),
                "files": run_files,
            }

    inventory = {
        "campaign_id": CAMPAIGN_ID,
        "total_experiments": 51,
        "completed_experiments": len(summaries),
        "hypotheses_count": len(hypotheses),
        "audit_reports_count": len(audits),
        "run_directories_count": len(runs),
        "summaries": summaries,
        "hypotheses": hypotheses,
        "audits": audits,
        "runs": runs,
    }

    out_path = EXP_DIR / "artifact_inventory.json"
    out_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    print(f"Artifact inventory written to {out_path} ({len(summaries)} summaries, {len(runs)} run suites)")


if __name__ == "__main__":
    main()

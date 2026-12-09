"""OpenEvolve evaluator for on-calculator C <calc> evaluator (Target 2).

Objective: Maximize code density (minimize binary size in bytes) and parse efficiency
while maintaining 100% bit-exact correctness across all 311 mathematical test vectors.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CALC_DIR = REPO_ROOT / "calc" / "stage3_calc_test"
SRC_FILE = CALC_DIR / "src" / "main.c"
BACKUP_FILE = CALC_DIR / "src" / "main.c.orig"
BIN_FILE = CALC_DIR / "bin" / "S3CALC.8xp"


def evaluate(program_path: str) -> Dict[str, Any]:
    cand_path = Path(program_path)
    if not cand_path.is_file():
        return {"combined_score": 0.0, "bit_exact": False, "reason": "missing candidate file"}

    # Backup original main.c if needed
    if not BACKUP_FILE.exists() and SRC_FILE.exists():
        shutil.copy(SRC_FILE, BACKUP_FILE)

    try:
        # Install candidate
        shutil.copy(cand_path, SRC_FILE)

        # Build with CEdev
        env = dict(os.environ)
        cedev_bin = str(REPO_ROOT / "CEdev" / "bin")
        env["PATH"] = f"{cedev_bin}:{env.get('PATH', '')}"

        # Clean old binary to ensure rebuild
        if BIN_FILE.exists():
            BIN_FILE.unlink()

        build_res = subprocess.run(
            ["make", "-C", str(CALC_DIR)],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )

        if build_res.returncode != 0 or not BIN_FILE.exists():
            return {
                "combined_score": 0.0,
                "bit_exact": False,
                "reason": f"build failed: {build_res.stderr[:300]}",
            }

        binary_bytes = BIN_FILE.stat().st_size

        # Host-side verification of all 311 vectors. eclipse_result_block.c needs TI
        # headers, so link a host stub that exits non-zero unless calc_mism == 0.
        host_bin = CALC_DIR / "host_calc_test"
        host_build = subprocess.run(
            [
                "clang", "-O2", "-std=c11",
                "-I", str(REPO_ROOT / "calc" / "eclipse_common"),
                "-I", str(CALC_DIR / "src"),
                str(SRC_FILE),
                str(Path(__file__).resolve().parent / "host_result_block_stub.c"),
                "-o", str(host_bin),
            ],
            capture_output=True, text=True, timeout=30,
        )
        if host_build.returncode != 0:
            return {"combined_score": 0.0, "bit_exact": False,
                    "reason": f"host build failed: {host_build.stderr[:300]}"}
        run_res = subprocess.run([str(host_bin)], capture_output=True, text=True, timeout=5)
        if run_res.returncode != 0:
            return {"combined_score": 0.0, "bit_exact": False,
                    "reason": f"host vector check failed: {run_res.stdout.strip()[:200]}"}

        # Baseline S3CALC.8xp is 7,220 bytes (measured 2026-11-18). Score = 10000.0 / binary_bytes
        # Reward smaller binary footprint
        score = round(10000.0 / binary_bytes, 4)

        return {
            "combined_score": score,
            "bit_exact": True,
            "binary_bytes": binary_bytes,
            "reason": f"passed 311 vectors, binary={binary_bytes}B",
        }

    except Exception as e:
        return {"combined_score": 0.0, "bit_exact": False, "reason": str(e)}
    finally:
        # Restore backup
        if BACKUP_FILE.exists():
            shutil.copy(BACKUP_FILE, SRC_FILE)

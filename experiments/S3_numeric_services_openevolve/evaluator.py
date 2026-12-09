"""OpenEvolve evaluator for ECLIPSE Numeric Services (Target 3).

Objective: Maximize algorithmic efficiency (e.g. division-free binary GCD, fast CORDIC,
overflow-free rational arithmetic) while maintaining 100% test pass rate across all CAS routines.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
NUM_DIR = REPO_ROOT / "calc" / "numeric_services"
SRC_FILE = NUM_DIR / "src" / "numeric_services.c"
BACKUP_FILE = NUM_DIR / "src" / "numeric_services.c.orig"
BIN_FILE = NUM_DIR / "bin" / "S3NUMSVC.8xp"


def evaluate(program_path: str) -> Dict[str, Any]:
    cand_path = Path(program_path)
    if not cand_path.is_file():
        return {"combined_score": 0.0, "bit_exact": False, "reason": "missing candidate file"}

    if not BACKUP_FILE.exists() and SRC_FILE.exists():
        shutil.copy(SRC_FILE, BACKUP_FILE)

    try:
        shutil.copy(cand_path, SRC_FILE)

        # Build with CEdev
        env = dict(os.environ)
        cedev_bin = str(REPO_ROOT / "CEdev" / "bin")
        env["PATH"] = f"{cedev_bin}:{env.get('PATH', '')}"

        if BIN_FILE.exists():
            BIN_FILE.unlink()

        build_res = subprocess.run(
            ["make", "-C", str(NUM_DIR)],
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

        # Test with host clang
        host_bin = NUM_DIR / "host_numeric_test"
        host_runner = NUM_DIR / "host_test_runner.c"
        host_build = subprocess.run(
            [
                "clang",
                "-O2",
                "-I",
                str(NUM_DIR / "src"),
                str(host_runner),
                str(SRC_FILE),
                "-o",
                str(host_bin),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )

        if host_build.returncode != 0:
            return {
                "combined_score": 0.0,
                "bit_exact": False,
                "reason": f"host compile error: {host_build.stderr[:200]}",
            }

        run_res = subprocess.run([str(host_bin)], capture_output=True, text=True, timeout=5)
        if run_res.returncode != 0:
            return {
                "combined_score": 0.0,
                "bit_exact": False,
                "reason": "host test suite assertion failure",
            }

        # Baseline S3NUMSVC.8xp is 5,387 bytes. Score rewards smaller binary & passing tests
        score = round(10000.0 / binary_bytes, 4)

        return {
            "combined_score": score,
            "bit_exact": True,
            "binary_bytes": binary_bytes,
            "reason": f"passed all CAS unit tests, binary={binary_bytes}B",
        }

    except Exception as e:
        return {"combined_score": 0.0, "bit_exact": False, "reason": str(e)}
    finally:
        if BACKUP_FILE.exists():
            shutil.copy(BACKUP_FILE, SRC_FILE)

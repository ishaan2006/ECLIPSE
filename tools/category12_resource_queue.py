"""Resource admission and concurrency queue for Category 1 & 2 campaign.

Enforces:
- At most 1 heavy MPS training/evaluation process at any time.
- At most 1 timed CEmu benchmark at any time.
- Bounded CPU evaluation workers (default max 4), pinning math threads to 1.
- Stale lock detection via process liveness and start time check.
- Durable job audit records in build/category12/<campaign_id>/jobs/.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import subprocess
import time
from collections.abc import Generator
from pathlib import Path

RESOURCE_LIMITS = {
    "mps_heavy": 1,
    "cemu_timed": 1,
    "cpu_eval": 4,
}


def _get_process_lstart(pid: int) -> str | None:
    """Return process start time string via ps, or None if pid is dead."""
    try:
        res = subprocess.run(
            ["ps", "-p", str(pid), "-o", "lstart="],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            out = res.stdout.strip()
            return out if out else None
        return None
    except (subprocess.SubprocessError, OSError):
        return None


def _is_process_alive(pid: int, expected_lstart: str | None = None) -> bool:
    """Check if process is alive and matches expected start time if provided."""
    actual_lstart = _get_process_lstart(pid)
    if actual_lstart is None:
        return False
    return not (expected_lstart and actual_lstart != expected_lstart)


class ResourceQueue:
    def __init__(self, campaign_root: Path) -> None:
        self.campaign_root = Path(campaign_root)
        self.jobs_dir = self.campaign_root / "jobs"
        self.locks_dir = self.campaign_root / "locks"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.locks_dir.mkdir(parents=True, exist_ok=True)

    def _lock_path(self, resource: str, slot: int) -> Path:
        return self.locks_dir / f"{resource}_slot_{slot}.lock"

    def _meta_path(self, resource: str, slot: int) -> Path:
        return self.locks_dir / f"{resource}_slot_{slot}.json"

    def acquire(
        self,
        resource: str,
        job_id: str,
        owner: str,
        poll_interval: float = 1.0,
        timeout: float | None = None,
    ) -> tuple[int, object]:
        """Try to acquire a slot for `resource`. Blocks until acquired or timed out.
        
        Returns (slot_index, lock_file_handle).
        """
        if resource not in RESOURCE_LIMITS:
            raise ValueError(f"Unknown resource {resource}. Allowed: {list(RESOURCE_LIMITS.keys())}")
        max_slots = RESOURCE_LIMITS[resource]
        start_time = time.monotonic()

        while True:
            for slot in range(max_slots):
                lock_file = self._lock_path(resource, slot)
                meta_file = self._meta_path(resource, slot)
                fh = open(lock_file, "a+")  # noqa: SIM115
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    # Acquired lock! Check or overwrite metadata.
                    pid = os.getpid()
                    lstart = _get_process_lstart(pid) or ""
                    job_meta = {
                        "job_id": job_id,
                        "resource": resource,
                        "slot": slot,
                        "owner": owner,
                        "pid": pid,
                        "lstart": lstart,
                        "acquired_at": time.time(),
                    }
                    meta_file.write_text(json.dumps(job_meta, indent=2), encoding="utf-8")
                    
                    # Record durable job event
                    job_record_path = self.jobs_dir / f"{job_id}_{resource}_{int(time.time())}.json"
                    job_record_path.write_text(json.dumps(job_meta, indent=2), encoding="utf-8")
                    return slot, fh
                except (BlockingIOError, OSError):
                    fh.close()
                    # Check if lock holder is dead (stale lock recovery)
                    if meta_file.exists():
                        try:
                            data = json.loads(meta_file.read_text(encoding="utf-8"))
                            holder_pid = data.get("pid")
                            holder_lstart = data.get("lstart")
                            if holder_pid and not _is_process_alive(holder_pid, holder_lstart):
                                # The holding process died without unlocking.
                                # Removing the metadata file signals it is stale.
                                meta_file.unlink(missing_ok=True)
                        except (OSError, json.JSONDecodeError):
                            pass

            if timeout is not None and (time.monotonic() - start_time) > timeout:
                raise TimeoutError(f"Timed out waiting to acquire {resource} for job {job_id}")

            time.sleep(poll_interval)

    def release(self, resource: str, slot: int, fh: object, job_id: str) -> None:
        """Release slot lock and cleanup metadata."""
        meta_file = self._meta_path(resource, slot)
        try:
            if meta_file.exists():
                meta_file.unlink(missing_ok=True)
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fh, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                fh.close()


@contextlib.contextmanager
def resource_admission(
    campaign_root: Path,
    resource: str,
    job_id: str,
    owner: str,
    timeout: float | None = None,
) -> Generator[int, None, None]:
    """Context manager for acquiring and safely releasing a queued resource."""
    # Constrain threads for CPU bounds
    orig_omp = os.environ.get("OMP_NUM_THREADS")
    orig_mkl = os.environ.get("MKL_NUM_THREADS")
    orig_openblas = os.environ.get("OPENBLAS_NUM_THREADS")
    if resource == "cpu_eval":
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"

    rq = ResourceQueue(campaign_root)
    slot, fh = rq.acquire(resource, job_id, owner, timeout=timeout)
    try:
        yield slot
    finally:
        rq.release(resource, slot, fh, job_id)
        if resource == "cpu_eval":
            if orig_omp is not None:
                os.environ["OMP_NUM_THREADS"] = orig_omp
            else:
                os.environ.pop("OMP_NUM_THREADS", None)
            if orig_mkl is not None:
                os.environ["MKL_NUM_THREADS"] = orig_mkl
            else:
                os.environ.pop("MKL_NUM_THREADS", None)
            if orig_openblas is not None:
                os.environ["OPENBLAS_NUM_THREADS"] = orig_openblas
            else:
                os.environ.pop("OPENBLAS_NUM_THREADS", None)

# Independent Reviewer Audit: Resource Accounting & Queue Concurrency

- **Campaign ID:** `cat12_20261114_110715_1d28eb43`
- **Run ID:** `run_943dfcebad6c`
- **Auditor:** Independent Reviewer (`task_ffac8f615976`, `ctx_27941adcbe4e`)
- **Scope:** Concurrency controls, atomic resource locks, thread pinning, stale-lock detection, and calculator hardware memory limits.
- **Audit Date:** 2026-11-14

---

## 1. Executive Summary

This audit examined the resource admission queue, process serialization, and host resource governance implemented in `tools/category12_resource_queue.py`, alongside calculator resource budget constraints.

**Audit Verdict:** **PASS (ATOMIC LOCKING & THREAD CONSTRAINTS VERIFIED).**
The queuing mechanism reliably prevents resource thrashing on the Apple Silicon host by gating MPS heavy training/eval to at most 1 process, CEmu timed benchmarks to at most 1 process, and CPU evaluation workers to at most 4 processes with math threads pinned to 1. Calculator hardware bounds (64 KB RAM ceiling, 64 KB flash sectors) are strictly enforced.

---

## 2. Host Admission Queue Architecture

### 2.1 Concurrency Limits (`RESOURCE_LIMITS`)
```python
RESOURCE_LIMITS = {
    "mps_heavy": 1,    # Exclusive GPU/MPS access for training / heavy distillation
    "cemu_timed": 1,   # Exclusive CEmu autotester instance for cycle benchmarks
    "cpu_eval": 4,     # Bounded parallel workers for lightweight evaluation
}
```

### 2.2 Atomic Locking & Stale Lock Recovery
- **Lock Mechanism:** POSIX advisory file locking via `fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)` on dedicated slot files in `build/category12/<campaign_id>/locks/`.
- **Liveness & Lstart Verification:** If a lock file exists but cannot be acquired, the queue inspects the holding process's start time (`ps -p <pid> -o lstart=`). If the PID is dead or reused by an unrelated process with a different `lstart`, the stale metadata is purged, allowing clean failover without deadlock.
- **Thread Pinning:** Entering `cpu_eval` forces `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `OPENBLAS_NUM_THREADS=1`, restoring original values on exit. This prevents four workers from attempting to consume 40 CPU threads on an M-series Mac.

### 2.3 Empirical Verification of Lock State
During the audit, durable audit records and active lock files were inspected:
- `build/category12/cat12_20261114_110715_1d28eb43/jobs/test_job_cpu_eval_1794654951.json` (Lane B)
- `build/category12/cat12_20261114_110715_1d28eb43/jobs/test_mps_job_mps_heavy_1794655007.json` (Lane C)
Both locks were acquired, recorded with process timestamps, and cleanly released with lock descriptors closed. Live test acquisition confirmed that all slots returned to unlocked and acquirable state.

---

## 3. Calculator Hardware Resource Bounds

Any candidate arm proposing model architecture, quantization, or runtime modifications must strictly fit within the following hardware limits:

| Resource Dimension | Hardware Maximum | Safe Working Budget | Enforcement Mechanism |
|---|---:|---:|---|
| User RAM | 262,144 bytes (256 KB total) | <= 65,536 bytes (64 KB) | AppVar loading & heap allocation limits |
| Flash Sector Size | 65,536 bytes (64 KB) | 65,514 bytes (AppVar data max) | `convbin` / `calculator_appvar_io.py` |
| Flash Footprint | ~1.5 MB available flash | <= 10 sectors (~640 KB) | Sector archive tracking |
| Stack Space | Fixed eZ80 stack | <= 4 KB | Minimal recursion depth in C runtime |
| Arithmetic Range | Signed 24-bit (`-8,388,608` to `8,388,607`) | Signed 24-bit | `CalcRangeError` / Integer ALU overflow |

# Independent Reviewer Audit: Timing Setup & Instrumentation

- **Campaign ID:** `cat12_20261114_110715_1d28eb43`
- **Run ID:** `run_943dfcebad6c`
- **Auditor:** Independent Reviewer (`task_ffac8f615976`, `ctx_27941adcbe4e`)
- **Scope:** Timing domain classification, benchmark instrumentation, host vs. emulator boundary, unpacking/setup overheads, and prohibition against hardware extrapolation.
- **Audit Date:** 2026-11-14

---

## 1. Executive Summary

This audit evaluated the timing measurement methodology and instrumentation across all lanes in the Category 1 & 2 campaign. The governing principle from Section 7 of `ORCA_CATEGORY_1_2_SWARM_PROMPT.md` states:
> **"Timing must include setup/table construction/unpacking where the workload pays it. Keep host wall time, emulator ticks/cycles, and device timing in separate fields. Never transplant GPU or host speedups to the calculator."**

**Audit Verdict:** **PASS (STRICT DOMAIN PARTITIONING ENFORCED).**
The timing schema strictly isolates domain measurements. Concrete audit checks confirm that host execution wall-clock time is properly tagged `[host-int]` or `[host]` and is never confused with calculator cycle counts.

---

## 2. Timing Domains & Accounting Rules

Every recorded experiment arm in `tools/category12_result_schema.py` must declare its timing domain in `timing_domain`:

1. **`host_wall` (seconds):**
   - Measured via `time.monotonic()` or `time.time()`.
   - Represents developer turn-around time on Apple Silicon host.
   - Used for model training throughput, loss evaluations, and dataset transformation pipelines.
   - Baseline reproduction measured: 302.8s across 133 rows (~2.27s per row in single-threaded Python INT8 simulation).
2. **`emulator_ticks` / `emulator_cycles` (integer cycle count):**
   - Measured via `cemu-headless` instruction cycle counter.
   - Captures actual eZ80 instructions executed at 48 MHz.
   - Includes memory wait states, flash access penalties, and AppVar lookup overheads.
3. **`device_cycles` (hardware timer ticks):**
   - Measured via crystal hardware timers on physical TI-84 Plus CE.
   - Marked **OUT OF SCOPE** for this campaign (per AGENTS.md Hard Rule 1: *"There is no device. Never write that anything 'runs on the calculator'"*).

---

## 3. Overhead Accounting Requirements

Lanes testing compression, caching, or lookup tables (specifically Lane B: D006; Lane E: T001, T003, T006, T070; Lane K: T074) must obey the following accounting rules:

1. **Amortized vs Per-Query Cost:**
   - One-time setup (e.g. decompression of AppVar into RAM, building nonlinearity lookup tables) must be accounted for. If a technique requires 2,000,000 cycles to initialize but saves 50 cycles per token, the breakeven threshold ($N_{\text{tokens}} = 40,000$) must be explicitly reported.
2. **Cache Simulation vs Measured Cache:**
   - A simulated hit-rate in Python does not substantiate a cycle speedup. The cycle overhead of hash-table lookups, tag comparisons, and cache eviction on the 48 MHz eZ80 processor must be included in the net speedup calculation.
3. **CEmu Gating:**
   - All emulator benchmarks must run under the `cemu_timed` resource queue lock (`tools/category12_resource_queue.py`) with at most 1 active instance to prevent OS scheduling jitter from skewing cycle-accurate timing.

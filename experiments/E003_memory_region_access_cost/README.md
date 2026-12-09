# E003: memory access costs (RAM, VRAM, archived flash)

Status: done in CEmu on the stand-in ROM ([CEmu-standin-rom]). Device run: not done (P1-T05, needs the physical calculator).
Label of all numbers: `[CEmu-standin-rom]`. These are NOT numbers for the human's TI-84 Plus CE Python on OS 5.8.5.

Question: what does one read cost from RAM, VRAM and an archived AppVar, at 8-bit and 24-bit widths, for a sequential
walk and a strided walk? Hypothesis (pre-registered): `hypothesis.md`.

Setup: `calc/bench_memory_regions` (program BENCHMEM, 32 kernel measurements). Element counts:
8-bit small 8192 bytes, large 30000 bytes; 24-bit small 2730 elements (8190 bytes), large 10000 elements (30000 bytes).
The large size is 30000, not 64 KB: the linker's BSS+heap window is about 61 KB (`CEdev/meta/makefile.mk`).
Archive: AppVar `ECMEM`, 30000 bytes, made by `source/make_archive_appvar_for_memory_test.py`, sent with `send-file archive`.
Strided walk: stride 1009 elements (1009 bytes at 8 bits, 3027 bytes at 24 bits); gcd with every length is 1.
Each measurement: 31 timed samples after a warm-up, overhead subtracted (shared protocol in
`calc/eclipse_common/eclipse_benchmark_protocol.c`), median recorded. Every loop body stores to a volatile sink.

Reproduce (from the repository root):

    export PATH="$PWD/CEdev/bin:$PATH"
    make -C calc/bench_memory_regions
    .venv/bin/python experiments/E003_memory_region_access_cost/source/make_archive_appvar_for_memory_test.py
    for n in 1 2 3; do .venv/bin/python -m tools.run_calculator_program_in_cemu --rom eclipse_private/calculator.rom \
        --send-archive build/E003/ECMEM.8xv --send calc/bench_memory_regions/bin/BENCHMEM.8xp \
        --launch-keys "prgm,delay:300,down,delay:300,enter,delay:300,enter" --rom-label CEmu-standin-rom \
        --max-emulated-ms 600000 --work-dir build/cemu_runs/e003 --json-out experiments/E003_memory_region_access_cost/raw/run$n.json; done
    .venv/bin/python experiments/E003_memory_region_access_cost/analysis.py

Raw runs: `raw/run1.json` to `run3.json` (identical medians, zero run-to-run spread). Table: `results.csv`.
Summary and figure: `summary.md`, `figures/per_access_cycles_by_region.png`. Conclusions: `conclusions.md`.

# E002: instruction and small-kernel costs

Status: done in CEmu on the stand-in ROM. Device run: not done (needs the physical calculator, P1-T05).
Label of all numbers: `[CEmu-standin-rom]`.

Question: what does one 8-bit add, 24-bit add, 32-bit add, 8x8 multiply, shift, and non-inlined call cost on the eZ80
as compiled by CE toolchain v15.0 (clang 19.1.0), and does clang emit `MLT` for the 8x8 multiply?

Setup: `calc/bench_microbenchmarks` (program BENCHMIC). Each kernel runs 1000 iterations. Every iteration stores the
accumulator to a volatile sink, so the loop cannot be folded (see `conclusions.md`). The shared protocol
(`calc/eclipse_common/eclipse_benchmark_protocol.c`) measures 31 runs after a warm-up, subtracts the start/read
overhead, and reports median, min and max. The per-operation cost is `(kernel median - loop1000 median) / 1000`.

Reproduce (from the repository root):

    export PATH="$PWD/CEdev/bin:$PATH"
    make -C calc/bench_microbenchmarks
    .venv/bin/python -m tools.run_calculator_program_in_cemu --rom eclipse_private/calculator.rom \
        --send calc/bench_microbenchmarks/bin/BENCHMIC.8xp \
        --launch-keys "prgm,delay:300,down,delay:300,enter,delay:300,enter" \
        --rom-label CEmu-standin-rom --work-dir build/cemu_runs/e002 --json-out build/cemu_runs/e002/result.json
    .venv/bin/python experiments/E002_instruction_kernel_costs/analysis.py

Raw run: `raw/result_run1.json`. Table: `results.csv`. Summary and figure: `summary.md`, `figures/`.

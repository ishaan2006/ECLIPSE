# Five-layer minGRU projection benchmark

[CEmu-ti84ce-os5.8.2] Iteration 8 takes **17,564 median ticks** for 655,360 MACs
(0.02680054 ticks/MAC, 536.011 ms at 32,768 Hz). The K1 iter8 kernel adapted to
this workload takes **18,047 ticks**. The reduction is 483 ticks (2.68%).
The historical mixed-width K1 measurement of 9,778 ticks for 360,448 MACs
projects to about 17,780 ticks at this size [estimate].

## Workload and correctness

The binary export is `build/S3-T20/stage3_t17_integer/stage3.eclipse.bin`.
Its JSON tensor index selects both 256 × 256 projections in mixers 0, 1, 2, 4
and 5. The timed region covers the ten archived matrix products, activation
patching, signed bias correction and requantization to i16. Sigmoid, candidate
activation, recurrent state updates and the rest of the model are outside this
matmul benchmark.

Five deterministic INT8 vectors are drawn with the K1 generator seed. Each gate
and candidate use the same vector within a mixer. We reuse K1GP0/K1GP1 for the
first gate and check its input and expected outputs against K1IN. The other
nine matrices use the K1 biased-u8 row format in 18 archived AppVars. All ten
exported shifts are 9. The fixed-shift builds specialize to the supplied uniform
shift after validating each projection. This export measures only the shift-9 path.

[host-int] The oracle uses NumPy int64 dot products and
`reference/stage3_shift_requantization.py` for nearest rounding with ties away
from zero. The packer checks the signed accumulator bound for every exported
row. For every build, CEmu compares all 2,560 signed outputs after the warm-up
and each of 31 timed passes. Every output slot starts each pass poisoned. The
host also checks the final output FNV-1a value (`336c6f86`). Archive lookup,
loading the inputs, poisoning, and verification are outside the timer.

## Results

| Iteration | Change | Median ticks [CEmu-ti84ce-os5.8.2] |
|---:|---|---:|
| 0 | K1 iter8 seed adapted to ten projections | 18,047 |
| 1 | Patch the activation operands five times per pass | 17,789 |
| 2 | Share bias and shift setup within a pair | 17,787 |
| 3 | Alternate gate and candidate by 128-row chunk | 17,826 |
| 4 | Start from iteration 2 and reuse the archive bank-locality check | 17,784 |
| 5 | Emit straight-line shifts for the export | 17,753 |
| 6 | Load the rounding constant as an immediate | 17,724 |
| 7 | Share the arithmetic shift across both signs | 17,713 |
| 8 | Patch and sum activation pairs in assembly | **17,564** |

Alternating chunks cost 39 ticks relative to iteration 2. The winner keeps each
projection contiguous and uses bank-local `pop.sis bc` for every weight pair.
All 20 chunks fit within individual banks on this saved state. A 24-bit stack
fallback handles other placements. Sharing the activation patch saved 258 ticks,
the largest individual gain. The measured reduction exceeded the 1% prediction.

## Reproduce

From the repository root with the local CEdev v15.0 toolchain, headless CEmu,
OS 5.8.2 ROM, saved state and T17 integer export present, run

```sh
.venv/bin/python experiments/S3_k1_dense_kernel/make_k1_appvars.py
.venv/bin/python experiments/S3_mingru_bench/run.py
```

Use `--iteration 8` on the second command for the winner alone. The runner
checks the ROM and saved-state digests, builds with K1's compiler settings
(`-Oz`), and calls `tools/run_calculator_program_in_cemu.py`. A full sweep
writes [results.csv](results.csv) with individual samples, median, range, IQR,
parent variant, exactness, hashes and program sizes. Each iteration's raw CEmu
result block and RAM dump are in `build/S3_mingru_bench/iteration_<n>/`.

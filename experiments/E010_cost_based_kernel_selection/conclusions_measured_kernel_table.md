# E010 measured kernel table: conclusions (P4-T10.3)

Label: CEmu-standin-rom. Measurements: raw/plain.json, raw/zero_point.json, raw/mlt.json (one CEmu run per variant,
14 layer shapes, 31 timed repetitions each, overhead removed by the shared protocol). Table: measured_kernel_table.csv.
Negative control: raw/plain_negative_control.json (one accumulator bit flipped on every shape; 14 of 14 mismatches).
Commit of the measurement program: see git_commit column (P4-T10.2, c065f06).

## Verdicts on the hypothesis (hypothesis_measured_kernel_table.md)

- Prediction 1 (MLT fastest on all 14 shapes): HOLDS. MLT is the fastest kernel on every shape.
- Prediction 2 (MLT speedup over plain C between 3.0 and 5.0 on every shape): FALSIFIED. The speedup is 3.53 at 16x10
  and 5.64 at 256x64; it grows with the row length. The 3 to 5 band was set from E006's network-level 4.44, which
  includes requantization and dilutes the dot-product speedup.
- Prediction 3 (zero-point within 0.9 to 1.1 of plain C on every shape): HOLDS. The ratio is 0.974 to 0.997, i.e. the
  zero-point rung saves 0.3 % to 2.6 % on every shape.
- Falsifying numbers as written in the hypothesis: prediction 2 fails (5.64 > 5.0 at 256x64). Recorded, not edited.

## What the table says

- MLT dominates. Per-shape MLT cycles are 17.7 % to 28.3 % of plain C cycles on the same shape.
- The zero-point rung is worth little here (under 3 %). Its benefit in E006 (2.4 %) is the same size.
- Because MLT is fastest everywhere, a per-layer selector over these three kernels chooses MLT on every layer. See
  results_measured_selection.csv (P4-T10.4): the per-layer choice equals the best fixed kernel on every network.

## Limits and open points (do not hide these)

1. Ladder totals do not match E006 network totals. Plain C, sum of the three MNIST layer medians: 14,438,463 cycles.
   E006 has 13,485,088 (plain kernel, rung 1) and 14,157,630 (full MLPINF program with requantization and argmax).
   The ladder plain sum is 7 % above the first and 2 % above the full program, although it does less work. MLT: the
   ladder sum is 2,623,194, against E006 2,961,364 (11 % lower). So the MNIST MLT speedup is 5.5 in the ladder and
   4.55 in E006. Probable cause: code layout and flash-cache state differ between the two programs (the ladder runs
   14 shapes in one program). The cause is NOT identified. Use the ladder for comparisons between kernels only, and
   do not quote its absolute totals as network time.
2. Kernel-only numbers: the ladder times the dot products of one layer, without requantization, ReLU and argmax.
3. Timer: TIMER_CPU wraps at about 16.7 M cycles. The largest measured layer (256x64, plain) is 11.2 M, below the wrap.
4. Weights are random (seeded). Cycle counts do not depend on values, but bit-exactness does: the host hash matched on
   all 14 shapes for all three kernels.
5. iqr is not reported: the protocol gives median, min and max only. min = median = max in every row (deterministic).
6. Stand-in ROM only (OS 5.3). The device is pending (H007 covers the older benchmarks; not part of this table).

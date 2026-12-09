# Hypothesis for E004 (written BEFORE any build or run)

Question: for one full dense int8 layer (256 inputs, 64 outputs, 16384 int8 weights, uint8 input activations in RAM),
how many cycles does one layer take when the weights live in (a) static RAM, (b) VRAM, (c) an archived AppVar (flash),
on the stand-in ROM ([CEmu-standin-rom])?

Kernel: for each output row, accumulate `int8 weight * uint8 activation` over 256 inputs (plain C, the MLPINF
arithmetic shape, no tricks). Weights are walked sequentially, row by row. Activations stay in RAM in all three cases.
The cost of one layer is dominated by the 8-bit multiply library call (E002: mul8 about 416 cycles per operation).

Predictions (falsification number in brackets). Full-layer cycles are the median of 31 samples, overhead subtracted.

1. VRAM and RAM weights give the same layer time within 2% [falsified if the difference is 2% or more of the RAM time].
   Reason: E003 measured identical per-access costs for RAM and VRAM.
2. The archived-weights layer is slower than the RAM-weights layer by less than 5% of the RAM time
   [falsified if the slowdown is 5% or more]. Reason: the multiply call costs about 416 cycles per MAC, so the
   E003 archive penalty (about 5 cycles per 8-bit sequential read) is a small fraction of each MAC.
3. The absolute archive penalty per layer is between 50% and 150% of the E003 prediction of 5 cycles per weight,
   i.e. between 40960 and 122880 cycles for 16384 weights [falsified outside that range].
   Reason: E003 measured an archive minus RAM difference of 5.00 cycles per 8-bit sequential access.
4. The layer result (64 int32 accumulators) is identical for all three weight placements [falsified if any differ].
   This is a correctness check, not a timing claim.

Caveat recorded before running: the weights are copied into VRAM before timing (setup, not timed). The copy overwrites
the display buffer, which is acceptable because the program does not draw. The E003 results are the only basis for
predictions 1 and 3; prediction 2 also depends on the multiply cost in E002.

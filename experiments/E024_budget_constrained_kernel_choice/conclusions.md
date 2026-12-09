# E024 conclusions (P4-T11.1, host arithmetic only)

Labels: bytes are exact host counts under the byte model in hypothesis.md. The cycle ratio is an ESTIMATE.

- P1 held: fixed INT8 for all 42 matrices is 4,255,744 bytes, above the 3,145,728-byte budget. A fixed INT8 format
  cannot ship in the archive.
- P2 held: the best feasible mix puts 28 of 42 matrices on INT8, which is 61.7 % of matrix MACs per token. Archive
  total 3,139,328 bytes, just under the budget.
- P3 held on the estimate: mix / fixed LUT cycles = 0.503 (ESTIMATE). This applies the E023 ratio of 5.13 to all
  shapes. It is not a measurement for six of seven shapes. P4-T11.2 is the test that can falsify it.

Caveats that could reverse the result (all open):
1. The INT8 kernel measured in E023 has one scale per output row. The Stage 2 ternary codes have one scale per
   group of 128 inputs. Folding group scales into a per-row kernel changes the model (quality), and per-group
   requantisation adds work that the 5.13 ratio does not include. The byte model above already assumes a per-row
   scale, so the archive count is only valid if that is exact (P4-T11.3 must decide).
2. The ratio is for a 256 -> 640 layer including table build (LUT) and quantisation (both). Other shapes may differ.
3. The archive budget is the manual's "about 3 MB", not measured on the device.
4. A fixed INT8 student was never compiled, so P1 is arithmetic, not a measurement.

What this does not show: that the compiler beats the best fixed format on the ORIGINAL G4 objective (cycles with
no budget). G4 verdict waits for P4-T11.3, and any pass is under the re-defined objective (DECISIONS.md).

## P4-T11.3 quality check (pass 20, host-CPU)

The INT8 matrices of the E024 mix use one scale per output row. The Stage 2 student uses one Q8.8 scale per group of 128
inputs, so the mix needs requantization. `source/mix_quality_check_on_host.py` rounds the 28 chosen matrices (their
dequantized ternary weights) to int8 with one scale per row and evaluates the E016 validation windows
(`quality_check_on_host.json`):

- baseline ternary g128 student: 1.5303517 nats
- E024 mix, 28 matrices per-row int8: 1.5303438 nats (-0.0000079)
- all 42 matrices per-row int8: 1.5303506 nats (-0.0000011)
- requantization error: max 0.38 % and mean 0.32 % of each matrix's maximum absolute weight

Verdict on quality: the mix does not lose validation loss. The requantized weights are not the ternary codes times group
scales exactly (the error is about 0.3 % of the matrix maximum), so the mix is a different model from the E016 student:
its INT8 matrices are per-row int8. That is the model the E024 byte count already assumed.

Cycle side: the 5.13 ratio is not like-for-like. The LUT layer (S2LUTOP) applies per-block Q8.8 scales in 64-bit arithmetic
and a 64-bit output requant. The zero-point MLT layer (ZPMLT) returns bare integer accumulators. P4-T11.2.1 fixes this
before any further ratio is used. G4 under the new objective stays unverdicted until P4-T11.2 and P4-T11.3 are done.

## P4-T11.2.1: like-for-like 256 -> 640 layer pair (CEmu-standin-rom)

Both programs ran the same Q16 input (LTOPIN), 1 warm-up and 31 timed runs, and matched their own host golden with
0 mismatches. Measured medians (32 kHz ticks): ternary LUT (S2LUTOP) 74275, INT8 row-scale (I8ROWS) 30956.
Like-for-like ratio LUT / INT8 = 74275 / 30956 = 2.40 [CEmu-standin-rom].

Predictions (hypothesis_layer_pair_256x640.md):
- P1 held: both bit-exact against their own golden (0 mismatches; I8ROWS FNV-1a 2311345053 equals the host manifest).
- P2 held: the INT8 layer is faster.
- P3 FALSIFIED: the ratio is 2.40, below the predicted 3.5 to 5.1. The E023 ratio 5.13 compared the bare MLT dot
  products (14472 ticks) against the LUT layer. Adding the work the INT8 kernel needs for a fair comparison costs
  about 16,500 ticks (about 2.1 times the bare dot products): the per-row 64-bit requantization (software 64-bit
  multiply on the eZ80), the 128-input chunking and the zero-point correction. The MLT dot products are no longer the
  dominant cost of the INT8 layer. Recorded as is.
- P4 held: the INT8 output differs from the LUT golden by at most 155 of 1.5e5 (0.11 % of the maximum), host check.

Consequence for G4: the E023 ratio 5.13 must not be used anywhere. The like-for-like ratio at this shape is 2.40. The
64-bit requantization is the cost to attack first (for example 32-bit requant with a shift that keeps products in
24 bits, if the accumulator bound allows it), but that is an optimization and not part of P4-T11.2.1.

## P4-T11.2.2: the other three shapes (CEmu-standin-rom, 1 warm-up, 31 timed runs, 0 mismatches in all six programs)

Medians, 32 kHz ticks (results.csv):
| shape (letter) | matrices | LUT | INT8 row scale | LUT / INT8 |
| --- | --- | --- | --- | --- |
| 256 -> 256 (A) | wq, wo | 32884 | 14457 | 2.27 |
| 640 -> 256 (B) | w2 | 77803 | 29104 | 2.67 |
| 256 -> 64 (C) | wk, wv | 12368 | 6802 | 1.82 |
| 256 -> 640 (pair) | w1, w3 | 74275 | 30956 | 2.40 |

Caveat on process: the hypothesis for these shapes was NOT written before the run. The data are descriptive. The
selection hypothesis (hypothesis_selection_with_measured_ticks.md) was written and committed before its script ran.

Data: shapes A, B, C use seeded random ternary codes and Q8.8 scales (the timing has no value-dependent branch). The
host checks confirmed that the LUT golden formula reproduces the real 256 -> 640 layer exactly (LTOPGO).

## P4-T11.3: budget-constrained selection with measured ticks (E024 v2)

See selection_with_measured_ticks.json. Two inputs changed from v1:
1. Ticks are measured for each shape (table above), not the single E023 ratio.
2. The INT8 byte model is 8 bytes per row (4-byte Q24 row scale and 4-byte row code sum), not 2. The row code sum is
   needed for the zero-point correction. The v1 slack was only 6,400 bytes, so the change matters.

Result [CEmu-standin-rom ticks; per-token totals are ESTIMATE sums of isolated layer calls]:
- fixed INT8 row scale for all 42 matrices: 4,334,080 bytes, does not fit 3,145,728.
- best feasible mix: 31 INT8 matrices, 3,142,400 bytes (fits), INT8 MAC share 0.6042 (v1: 0.6167).
- per token, sum of layer calls: fixed LUT 1,901,142 ticks; mix 1,215,068 ticks; ratio 0.6391.

Predictions of hypothesis_selection_with_measured_ticks.md:
- P5 held: the INT8 MAC share fell from 0.6167 to 0.6042.
- P6 held: the ratio 0.6391 is in [0.60, 0.80] and below 1.0.
- P7 held (the set changed): 31 matrices instead of 28. The quality check was rerun on the new set.

Quality of the new mix (host-CPU, validation loss in nats, E016 student as baseline):
- baseline ternary g128: 1.530352
- mix, 31 matrices per-row int8: 1.530351 (no loss)
- all 42 matrices per-row int8: 1.530351 (no loss)
- requantization error: max 0.38 % of each matrix's maximum weight, mean 0.32 %.
Answer to the P4-T11.3 question: ternary codes with group-128 scales are NOT exact in the per-row INT8 kernel. The
requantization error is small (above) and the validation loss does not change at the 6th decimal on this model.
This is one checkpoint and one validation split. Quality claims apply to this model only.

Caveat for G4: the 0.639 ratio is the sum of separately measured layer calls. No mixed program was built or run on
CEmu, so the mix is an estimate with measured parts. The archive byte count is exact for the stated byte model.

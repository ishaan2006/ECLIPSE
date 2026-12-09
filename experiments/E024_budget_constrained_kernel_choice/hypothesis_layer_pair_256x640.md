# E024 P4-T11.2.1 hypothesis: like-for-like 256 -> 640 layer pair (written before any run)

Question: when the INT8 kernel does the same post-processing as the ternary LUT kernel (activation quantization from
the Q16 input, per-row requantization with a 64-bit product, Q16 output), how does the whole-layer time compare?

Pair (both programs read the same Q16 input, LTOPIN from build/P5-T01.3.2, and must match their own host golden):
- LUT: calc/infer_stage2_ternary_ops (S2LUTOP): 2-bit ternary codes, one Q8.8 scale per 128 inputs (4 per row).
- INT8: calc/infer_int8_row_scale_layer (I8ROWS): int8 codes (requantized from the same dequantized weights),
  one uint32 Q24 scale per row, zero-point MLT dot products in 128-input chunks, correction 128 * (sum of
  activations + sum of row codes), 64-bit requant.

Predictions (each falsified by the stated number):
- P1: both programs report 0 mismatches against their own golden (bit-exact). Falsified by any mismatch.
- P2: the INT8 layer is faster than the LUT layer. Falsified if the LUT/INT8 median tick ratio is at most 1.0.
- P3: the like-for-like ratio LUT/INT8 is below the E023 ratio 5.13 (E023 compared bare accumulators, so the INT8
  side paid less work). Predicted range: 3.5 to 5.1. Falsified if the ratio is above 5.13 or below 3.5.
- P4: the INT8 layer's dequantized output stays within 2 % of the maximum golden value of the LUT output (max
  absolute difference / max absolute LUT output). Falsified above 2 %. This is a host check, not a device claim.

Confounds stated before the run:
- Both kernels time the whole layer from the Q16 input (activation quantization included), 1 warm-up, 31 timed runs,
  32 kHz tick timer, CEmu-standin-rom.
- The INT8 layer uses the MLT assembly (E006 rung 3); the LUT layer uses plain C with 64-bit arithmetic.
- No device data. The ratio is for one shape only; other shapes are P4-T11.2.2.

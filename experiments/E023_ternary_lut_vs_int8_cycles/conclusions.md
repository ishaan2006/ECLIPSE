# E023 conclusions (CEmu-standin-rom)

Measured on the stand-in ROM in headless CEmu, the same 256 -> 640 ternary layer (build/P6-T02.1 codes and
activations, 1 warm-up and 31 timed runs, 32 kHz ticks):

- INT8 zero-point MLT (ZPMLT): median 14,472 ticks = 0.4417 s, 0 mismatching accumulators.
- Ternary LUT (S2LUTOP): median 74,275 ticks = 2.2667 s, 0 mismatching outputs.
- LUT / MLT median ratio: 5.13.

Prediction 1 (LUT at least 2 times MLT) holds. Caveat: it was already visible in the pilot runs made before
hypothesis.md was committed, so it is a reproducibility result, not a fresh test.
Prediction 2 (rerun within 2 % of the pilot) holds: the rerun matched the pilot exactly, which is expected for a
deterministic emulator but is not evidence about real hardware.
Prediction 3 (zero mismatches) holds for both programs.

What the ratio does and does not say:
- It compares two existing implementations, not two equally tuned kernels. The MLT kernel is hand-written assembly
  (E006 rung 3). The LUT kernel is plain C with 64-bit arithmetic, and each run also quantizes the input and builds
  the 16-entry subset-sum tables. A tuned LUT kernel (assembly, or a 32-bit accumulator) could close part of the gap.
  No such kernel was built here, so the ratio is not a statement about the LUT idea itself.
- The timing region is the whole layer in both programs. The LUT run includes table build, the MLT run includes the
  activation sum, so the work is comparable but not identical.
- This is the stand-in ROM in CEmu, not the TI-84 Plus CE Python on OS 5.8.5. Device numbers are not available (H007
  to H011 are open).

Consequence for the P6 register: the LUT row in docs/p6_ablations.md now has a CEmu cycle-equivalent number.
Its verdict is "LUT plain C is 5.1 x slower than INT8 MLT assembly on the same layer", not a verdict on the
ternary LUT method.

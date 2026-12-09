# E034 S3-T09.2 and S3-T09.3 results

## Bit-exact verification

- Result label: `[CEmu-standin-rom]` (OS 5.3 stand-in ROM; no device result).
- Build: `calc/stage3_table_test/bin/S3TAB.8xp`, CEdev 19.1.0.
- Input vectors: all 256 committed signed-24-bit requantization vectors and each of the three 256-entry activation tables (ReLU squared, sigmoid, exp).
- CEmu result block: `run_status=COMPLETE`, `shift_mism=0`, `relu_mism=0`, `sigm_mism=0`, `exp_mism=0`, `shift_vecs=256`.
- Verification: L2 bit-exact against the committed host golden vectors/tables.

## Timing

- Label: `[CEmu-standin-rom]`, Timer 2 `TIMER_CPU`, 48 MHz.
- Compared 256 synthetic signed-24 inputs, eight passes per sample. The baseline follows the S2MIX multiply-by-128 then shift-by-8 expression for a power-of-two scale; the candidate uses the signed nearest/ties-away shift helper. Both clamp to ReLU output and output checks matched (0 mismatches).
- 31 samples per arm; medians/min/max are in `results.csv`. Median baseline 5,387,845 cycles; shift helper 8,762,381 cycles; ratio 1.6259. All Timer2 reads remained below 2^24, so no wrap occurred.
- The preregistered >=10% speedup hypothesis (ratio <=0.90) is falsified. This generic signed helper is 62.59% slower on the measured microbenchmark; do not replace the S2MIX path with this helper for speed. E028 full-forward requantization remains 6.69% of total median time, so the maximum possible whole-forward gain was already bounded.
- Scope limit: this isolates the two scalar expressions in a CEmu microbenchmark rather than timing a complete S2MIX model forward with the new path substituted. The negative result is sufficient to reject this helper as a speed optimization; it does not claim a full-model speedup.
- A direct script invocation initially failed to import the package because it bypassed module execution; rerun with `python -m tools.run_calculator_program_in_cemu` succeeded. An initial 32-pass attempt exceeded the 24-bit timer span; it was discarded and repeated with eight passes per sample.

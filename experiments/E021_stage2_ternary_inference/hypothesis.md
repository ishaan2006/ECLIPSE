# E021 hypothesis (written before any run)

Question: does the Stage 2 ternary student (P5-T01.1 IR, g128 Q8.8 scales, int8 KV codes with int32 Q16 steps) run
32 greedy tokens from BOS on the calculator program S2FWD, bit-exact with the host integer reference, and what does one
token cost in CPU cycles?

Predictions (each one can be wrong):
1. Positive run: hash_mism = 0, token_mism = 0, first_mism_step = 32 (no mismatch) in CEmu-standin-rom.
   Falsified by any mismatch: a bit-exact failure means the port is wrong, not the number.
2. Negative control (ECSW00 with one flipped ternary code, build/P5-T01.4.3-negative): hash_mism + token_mism >= 1,
   and first_mism_step = 0 (the flip is in layer 0, so it changes step 0). Falsified if no mismatch: the check is blind.
3. Cycles: gen_cpu_cycles (Timer 2 at 48 MHz, 32 steps, one read before and after) is between 3.2e8 and 6.4e9 cycles
   [ESTIMATE, 0.2 to 4 s per token at 48 MHz]. Outside that range the estimate was badly wrong; the number is still reported.
4. Timer cross-check: gen_cpu_cycles / 48,000 ms agrees with the runner's emulated time delta
   (emulated_milliseconds_at_finish - emulated_milliseconds_at_launch) within 10 %. Falsified if the gap is larger: then
   the Timer 2 CPU clock is not 48 MHz in CEmu-standin-rom and the cycle column is not usable (report seconds only).
5. Repeatability: three positive runs give the same gen_cpu_cycles within 1 %. Falsified if they differ more: the run has a
   non-deterministic input (e.g. timer start), and the result is reported as a range.

Timer wrap: one 32-bit read covers 89 s at 48 MHz. Prediction 3 implies 32 tokens take under 2 minutes; prediction 4 checks it.

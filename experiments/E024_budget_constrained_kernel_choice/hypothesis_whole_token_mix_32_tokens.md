# E024 hypothesis: whole-token ratio of the E027 mix against the all-ternary S2FWD (P4-T11.4.4, committed before the timed runs)

Question: when the 18-matrix mix (E027, S2MIX program) generates 32 greedy tokens in CEmu-standin-rom, how does its
emulated time per token compare with the all-ternary S2FWD program (E021)?

Baseline (measured, E021, CEmu-standin-rom): S2FWD = 4,376,000 emulated ms for 32 tokens = 136,750 ms per token
(three identical repetitions). Timing method is the same as E021: runner emulated clock from launch to finish.

Prediction 1 (ratio of the sum of isolated layer calls, E027): 0.843. Whole-token ratio predicted in 0.79 to 0.89.
Prediction 2 (correctness): the S2MIX run matches the mixed golden (golden/stage2_mix, regenerated for E027) at all 32
steps: 0 hash mismatches and 0 token mismatches.
Prediction 3 (archive): the program loads all 63 AppVars with 0 refusals (E027 fit test) and the emulated run completes.

Falsified if: the whole-token ratio is below 0.70 or above 1.00, or any hash or token mismatch appears, or a refusal.
Labels: CEmu-standin-rom. Not device numbers. Repetitions: 3 (deterministic emulated clock; E021 showed identical values).

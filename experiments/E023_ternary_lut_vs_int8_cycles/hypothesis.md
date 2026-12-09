# E023 hypothesis: ternary LUT layer vs INT8 zero-point MLT layer on the same 256 -> 640 layer

Question: on the same ternary codes and the same uint8 activations (build/P6-T02.1), how many CEmu cycles-equivalent
ticks does one whole layer take with the subset-sum LUT kernel (S2LUTOP, plain C) and with the INT8 zero-point kernel
(ZPMLT, MLT assembly from calc/infer_mnist_int8_mlp/asm)? Timing: 32 kHz tick timer, 1 warm-up and 31 timed runs.
Labels: [CEmu-standin-rom].

Order of events (kept for transparency): two pilot runs of both programs were made BEFORE this file was written
(LUT 74,275 ticks median, MLT 14,472 ticks median, zero mismatches in both). Those pilots saw the data, so
Prediction 1 below is not a fresh test. The rerun measured after this commit is the result that counts.

Prediction 1: the LUT layer median is at least 2 times the MLT layer median. Falsified if the ratio is below 2.
(Pilot ratio 5.13, so this prediction was already seen to hold before the file was written.)
Prediction 2: the rerun medians of both programs are within 2 % of the pilot medians (the timer is deterministic in
CEmu, so large drift would mean the measurement is not stable). Falsified if either differs by more than 2 %.
Prediction 3: both programs report zero mismatching accumulators or outputs against the host expected values.
Falsified by any nonzero mismatch count.

Confounds, stated before the run: the LUT program is plain C with 64-bit arithmetic and includes activation
quantization and table build; the MLT program is hand-written assembly over a shared zero-point trick. The ratio
compares two existing implementations, not two kernels written with the same effort. Only the timed region is the
whole layer in both programs.

# E024 hypothesis: per-matrix kernel choice under the archive budget (Stage 2 student)

Written BEFORE any measurement or analysis script in this folder runs.

Why this objective (agent, DECISIONS.md): the previous G4 plan used peak RAM. A fixed INT8 format has the smallest
RAM of any kernel choice, so a per-layer mix can at best tie it. That objective cannot pass, so it is dropped.
Objective used here: decode cycles per token of the Stage 2 student, subject to two budgets:
archive bytes <= 3 MiB (3,145,728 bytes; the manual's "about 3 MB" archive, MED confidence) and the RAM budget
already in docs/stage2_memory_budget.md (no change in RAM between kernels is assumed here).
Baseline: the best FIXED format that fits the archive budget.

Labels: archive bytes are exact host counts (IR and budget doc). Cycle ratios are [CEmu-standin-rom] only for the
256 -> 640 shape (E023); other shapes are [ESTIMATE] until P4-T11.2 measures them.

Byte model (stated assumptions):
- ternary LUT matrix: N*M/4 bytes of 2-bit slots + M*(N/128)*2 bytes of Q8.8 group scales (as in build/P5-T01.1).
- INT8 zero-point matrix: N*M bytes + M*2 bytes of Q8.8 row scales [ASSUMPTION: the INT8 kernel uses one scale per
  output row; whether this is exact for ternary codes with group-128 scales is open, see P4-T11.3].
- Fixed non-matrix archive items (tied embedding, norms, RoPE, exp and sigmoid tables): 1,341,952 - 1,044,480 = 297,472
  bytes, unchanged in every assignment.

Predictions (each falsified by the stated number):
- P1: fixed INT8 for all 42 matrices does not fit the 3 MiB archive. Falsified if its total is <= 3,145,728 bytes.
  Expected total is about 4.2 MB, so this is nearly certain from arithmetic.
- P2: a per-matrix mix fits the archive and puts at least 40 % of the matrix MACs (per token) on INT8.
  Falsified if the best feasible knapsack gives an INT8 MAC share below 40 %.
- P3: with the E023 ratio (LUT ticks / INT8 MLT ticks = 5.13) applied to every shape, the best feasible mix
  costs at most 60 % of fixed LUT cycles per token. Falsified if the ratio of cycles is above 0.60. This
  prediction uses an ESTIMATE for four of the seven shapes and is retested in P4-T11.2.
- P4: the best feasible mix keeps the embedding and output head on the existing INT8 path (no change). Falsified
  if the knapsack moves them (they are not in the 42-matrix set, so this is true by construction; checked anyway).

Confounds stated before the run:
- Cycle ratios are for whole layers including table build (LUT) and activation quantization (both kernels in E023).
  Per-matrix costs are summed, which ignores attention, RoPE, softmax and KV-cache costs (not changed by the choice).
- The budget is the archive size assumed from the manual, not measured on the device (H001 answered offline).
- A fixed INT8 format was never compiled for Stage 2; P1 is an arithmetic check, not a measurement.

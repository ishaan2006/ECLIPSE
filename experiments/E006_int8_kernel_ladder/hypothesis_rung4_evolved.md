# E006 rung 4: OpenEvolve search on the MLT dot-product kernel (written before the run)

Seed: rung 3 kernel, calc/infer_mnist_int8_mlp/asm/dot_row_mlt.s, 2961364 cycles per inference [CEmu-standin-rom].

Mechanism for a gain: the inner loop reloads the loop counter and zeroes HL on every element and does 16-bit adds;
unrolling by two or reordering the zeroing and the loads could save some of the ~140 cycles per MAC.

Predictions (written before any candidate was evaluated):
1. The search accepts at least one bit-exact candidate that is faster than the seed.
2. The best accepted candidate is at least 5 % faster than the seed (combined_score >= 1.05).
   FALSIFIED if the best bit-exact candidate scores below 1.05 (including the case of no faster candidate).
3. No candidate is more than 3x faster than the seed. If one is, it is treated as a bug until a second,
   independent check (clean rebuild, negative control, and a golden check on the device later) explains it.
4. Most LLM-written candidates are rejected (build error or mismatch); the acceptance rate is below 50 %.
   FALSIFIED if at least half are accepted.

Budget: 30 OpenEvolve iterations with qwen2.5-coder:7b (local, free). A result of "no improvement" is valid.

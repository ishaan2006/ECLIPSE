# Conclusions (E002, [CEmu-standin-rom] only)

Per operation over the loop baseline (cycles, median of 31 runs, 1000 iterations per kernel):

| operation | cycles per operation |
| --- | --- |
| add8 (uint8 accumulator) | 90.1 |
| add24 (unsigned int) | 96.2 |
| shr8 | 98.2 |
| call (noinline, one int argument) | 249.1 |
| add32 (uint32) | 374.2 |
| mul8 (uint8 x uint8 -> uint16) | 416.2 |

1. The hypothesis held for the first two predictions: add8 < add24, and add32 is about 3.9x add24 (not 2x as predicted;
   the prediction was a lower bound and the result is well above it). It is larger because add32 calls
   `__lcmpu` and `__ladd` (see `obj/lto.s` of calc/bench_microbenchmarks).
2. The multiply prediction is falsified: clang-ez80 19.1 does not emit `MLT` for this kernel. It widens to int, calls
   `__sand` and `__smulu` (`grep -i mlt obj/lto.s` returns no lines). A hand-written `MLT` kernel is therefore a real
   ladder rung for E006 (P2-P4), not a compiler freebie.
3. These are costs of compiled kernels, not raw instruction latencies. Every iteration includes a volatile 24-bit
   store and sometimes a stack frame (`__frameset`), so the per-operation numbers include that overhead.
   Use the differences between kernels, not the absolute values, until E002 is repeated with a hand-written
   assembly loop.
4. Measurement artefacts found during this experiment (kept in the repo history, do not repeat):
   - An empty `asm volatile("")` in the loop does not stop clang from folding add8 to a constant (the answer 44 =
     sum of 0..999 mod 256 appeared as a constant load). Fixed by the volatile sink store.
   - The asm constraint `"+r"` on 8-bit and 24-bit values crashes the eZ80 backend (G_ANYEXT legalization).
   - timer_Get() on a CPU-rate timer hangs (see FACTS.md). Fixed with timer_GetSafe.
5. Limits: CEmu timing model, stand-in ROM (not the Python edition), no device check yet (P1-T05). Nothing here may be
   quoted as a device number.

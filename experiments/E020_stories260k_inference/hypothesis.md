# E020 hypothesis (written before any timing run)

Question: how long does one stories260K forward pass (one token, sequence position 31, KV cache of 32 positions)
take in program LLAMAI on the stand-in ROM in CEmu?

Prediction (falsifiable):
1. Median time per token is between 1.0 s and 10.0 s. A value outside this range means the timer or the
   model build is wrong, not that the hypothesis is interesting.
2. The spread over 31 repetitions (max minus min) is below 1 percent of the median. A larger spread would mean
   the emulator timing is not stable enough to report a median.
3. The measured tokens per second (1 / median time) is between 0.1 and 1.0. The manual's Stage 1 target is
   roughly 1 token per second for Stage 2 only, so Stage 1 is expected to be slower.

Basis: the MNIST MLP runs about 14 million CPU cycles per inference (E006, [CEmu-standin-rom]). The stories260K
forward pass does about 0.26 million int8 weight multiplies per token plus attention. At a similar cost per
multiply this gives about 1e8 to 2e8 cycles, which is 2 to 4 s at 48 MHz. The 1.0 to 10.0 s band is wide on
purpose.

Measurement: Timer 2 on the 32768 Hz clock (TIMER_32K), because a forward pass is far longer than the 24-bit
range of the 48 MHz CPU timer (about 0.35 s). Resolution is 1 tick, about 30.5 microseconds. The result is
recorded in ticks and converted to seconds on the host, so it does not depend on the CPU clock setting.

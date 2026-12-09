# Five minGRU projection pairs

[host-int] Ten exported 256 × 256 matrices produce 2,560 signed 16-bit projection
outputs per pass. Use five independently drawn K1-style INT8 inputs, sharing one
within each gate/candidate pair. Mixer 3 is attention and is excluded.

[ESTIMATE] Scaling the historical K1 median by MAC count predicts about 17,780
ticks. Measure a dedicated seed with one activation patch per projection first.
Prediction: at least one of eight changes will save 1% against that measured
seed. Reject this prediction if the best correct median exceeds 99% of the seed.
Reject any kernel with one mismatching output or a different host output hash.

Test paired activation reuse, bank-aware streaming, chunk order and fixed
shift epilogues. Use one warm-up and 31 timed passes per build. Include
per-layer activation setup in each timed pass, keep AppVar transfer and
correctness checks outside the timer, and record regressions.

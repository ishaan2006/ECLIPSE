# E022 conclusions: Stage 2 teacher (host-MPS)

Run: 30,000 iterations, batch 32 x 256 tokens (about 246 M tokens), 3.2 hours wall time (11,563 s), results.csv.

Predictions (hypothesis.md):
1. HOLDS. Final validation loss 1.322 nats (below 2.0).
2. FALSIFIED. Validation loss at iteration 1000 was 2.022 nats, not above 3.0. The curve starts lower than predicted:
   the teacher is already useful after 1,000 iterations.
3. HOLDS. Final validation 1.322 against training loss about 1.38 at the end (gap 0.06, under 0.15).
4. HOLDS. Wall time 3.2 hours, inside the 2 to 4 hour window.

Samples: samples.txt. The five greedy samples are identical. Greedy decoding is deterministic, so five greedy samples
from BOS give one story. The plan asked for "5 greedy samples"; this is recorded as a limitation. Diversity of the teacher
is not measured here. The first 128 tokens read as coherent children's story text.

Caveat: validation uses 20 fixed windows (seed 1234). Loss is measured on TinyStories validation tokens; the
teacher's quality is not compared with any published TinyStories model.

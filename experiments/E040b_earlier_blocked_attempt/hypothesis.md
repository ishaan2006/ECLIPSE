# E040b repetition and novelty token weights — [paper: 06 and 04]

## Prediction

Starting from the v2 checkpoint, applying n=3 prior-update token weights with floor 0.2 and equal-baseline per-bucket softmax weights at KL budget ln(2) will yield a small gain on selection classes B and D. Predicted paired net gain is 0–4 of 133 rows [mine], below the keep threshold.

## Falsification and keep rule

The prediction is falsified if the paired selection comparison yields b - c >= 5 rows and one-sided sign-test p < 0.1, provided the drift guard and overfit monitor pass. Floor 0.05 is considered only if floor 0.2 is inconclusive, as specified by the task brief.

## Protocol

This arm is run only after the E039 shipped-mode verdict resolves the decode mode. From the incumbent checkpoint, use 300 iterations at 0.25x the E036 learning rate, freeze shifts, and select every 50 iterations on the fixed 133 rows. Do not use the 150-row eval for selection. O74 history is training-only; O75 uses equal baseline buckets.

## Current status

No E040b training or selection run has been performed. The E039 prerequisite is unresolved in this checkout, so this hypothesis is committed before any run and the experiment remains blocked.

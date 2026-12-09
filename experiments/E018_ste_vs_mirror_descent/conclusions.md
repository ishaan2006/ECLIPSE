# E018 conclusions: straight-through estimator vs mirror-descent tanh (host-MPS)

Arm (b) is an approximation of Ajanthan et al. (arXiv 1910.08237), with deviations listed in hypothesis.md: AdamW instead of MDA-Adam,
fixed group scales, beta growth 1.1 per 100 iterations, and the beta-to-infinity ternary map as the hard quantizer.

| Arm | Final validation, deployed (hard) model (nats) | Sign agreement with teacher | Seconds per iteration |
| --- | --- | --- | --- |
| (a) STE | 1.5304 | 0.979 | 0.42 |
| (b) MD-tanh (approx.) | 1.6439 | 1.000 | 0.43 |

Arm (b) also logged a soft-forward validation of 1.588 at iteration 4,000; that soft model is not what is deployed. The hard quantization
costs 0.056 nats at the end of training, so the annealing did not fully reach the discrete model within 4,000 iterations.

Predictions:
1. HOLDS. MD-tanh is 0.114 nats higher than STE (threshold 0.02).
2. FALSIFIED. Sign agreement differs by 0.021 (1.000 against 0.979), above the 0.02 limit. Arm (b) keeps every nonzero sign
   of the teacher; the difference is small, but the prediction said below 0.02.
3. HOLDS. Time ratio 1.01 against the 1.3 limit.

Winner by validation loss: arm (a), STE. The gap is above the 0.02 threshold, so the simpler and better arm wins. This is the
straight-through quantizer used by the export (P4-T07).

Caveats: one seed and one budget (4,000 iterations) for a method designed for longer schedules; the paper's MDA-Adam optimizer and its
scale handling were not reproduced, so this result tests only the approximation described here, not the published method.

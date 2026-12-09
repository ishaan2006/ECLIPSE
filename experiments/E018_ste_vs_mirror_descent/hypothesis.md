# E018 hypothesis: straight-through estimator vs mirror-descent tanh quantization (PyTorch MPS, host)

Written before the E018 runs (manual 10.2). Labels: [host-MPS]. Arm (a) is the E016 "rotation none" run, reused.

Shared: ternary g128 layers, teacher initialization, 0.5 KL + 0.5 cross entropy, same peak learning rate 3e-4 and
minimum 3e-5, cosine schedule with 100 warm-up iterations, 4,000 iterations, batch 32 x 256, seed 0, no rotation.

Arms:
- (a) STE: the E016 "rotation none" run (latent weights, straight-through quantizer).
- (b) Mirror-descent tanh (MD-tanh), approximated. Ajanthan et al. (arXiv 1910.08237) Table 1 ternary map on latent weights
  normalized by the group scale theta = W / s_g, with s_g the group mean |w| at initialization:
  soft forward 0.5 * (tanh(beta (theta + 0.5)) + tanh(beta (theta - 0.5))), beta = 1.1^floor(iteration / 100)
  (the paper's code uses 1.01 per 100 iterations; 1.1 reaches beta about 45 within the 4,000-iteration budget).
  Training updates theta with AdamW through the soft map (straight-through in the sense of the paper's Eq. 12).
  Final model: the beta to infinity limit 0.5 * (sign(theta + 0.5) + sign(theta - 0.5)), giving codes in {-1, 0, +1}.
  DEVIATIONS (recorded): (1) AdamW instead of the paper's MDA-Adam optimizer (not read in the paper summary);
  (2) fixed group scales instead of the paper's untested scale handling; (3) the final hard rounding is the beta limit
  of the ternary map, because the paper's code uses sign(), which cannot produce zeros for ternary weights.

Predictions (final validation loss, hard model, nats):
1. The MD-tanh arm is higher than the STE arm by at least 0.02 nats. FALSIFIED if MD-tanh is lower than STE or within 0.02.
2. The sign agreement with the teacher differs between the arms by less than 0.02 (absolute).
   FALSIFIED if the difference is 0.02 or more.
3. Wall time per iteration of the MD-tanh arm is at most 1.3 times the STE arm. FALSIFIED if larger.

Decision rule: the winner is the lower final validation loss. A difference below 0.02 nats goes to STE (SIMPLE_FIRST).
The MD-tanh arm's periodic validation events are soft (training forward) and are not the deployed model; only the
"validation_final_hard" event counts.

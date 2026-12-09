# E016 hypothesis: Hadamard rotation on vs off for the ternary g128 student (PyTorch MPS, host)

Written before any student training run (manual 10.2). Labels: [host-MPS].

Setup (both arms identical except the rotation):
- Architecture: the P4-T05 teacher architecture (dim 256, 6 layers, 8 heads, 2 KV heads, hidden 640, vocab 1024, tied embeddings).
- Ternary linear layers: wq, wk, wv, wo, w1, w2, w3 in every block. Shared quantizer: groups of 128 along the input
  dimension, scale = mean |w| per group, codes in {-1, 0, +1}, straight-through estimator (reference/ternary_group_quantizer.py).
- Embeddings (tied with the output layer) stay full precision in both arms.
- Initialization: both arms start from the trained teacher weights (E022 checkpoint). Rotation arm: W_rot = W diag(D) H / n.
- Rotation arm, input transform: z = H (D x) with H the unnormalized Walsh-Hadamard matrix and D a fixed random sign vector
  (seed 2026). This is applied only where the input size is a power of two: wq, wk, wv, wo, w1, w3 (input 256).
  w2 has input 640 (= 5 x 128), not a power of two, so w2 is NOT rotated in either arm. Recorded as a limitation.
- Loss: 0.5 * KL(teacher || student) + 0.5 * cross entropy (the E017 arm c loss), same for both arms.
- Budget (cut from the plan's 2-hour target): 4,000 iterations, batch 32 windows of 256 tokens, same seed, same data order.
  Learning rate: peak 3e-4, cosine to 3e-5, 100 warm-up iterations, weight decay 0.1, gradient clip 1.0.
  Reason for the lower learning rate: the students start from trained weights and must not forget them quickly.
- Validation: the teacher's fixed validation windows (20 batches of 32 x 256, seed 1234), cross entropy only.

Metrics per arm: final validation loss (nats), sign agreement between the effective unrotated student weights and the
teacher weights (fraction of nonzero student entries whose sign matches the teacher sign), fraction of zero codes.

Predictions:
1. The rotation arm reaches a lower final validation loss than the no-rotation arm by at least 0.05 nats.
   FALSIFIED if the rotation arm is not lower by at least 0.05 nats (differences below 0.05 count as "no benefit").
2. The rotation arm has a higher sign agreement with the teacher than the no-rotation arm (at least 0.01 higher).
   FALSIFIED if it is not higher by at least 0.01.
3. Wall time per iteration is at most 1.5 times the no-rotation arm (the extra cost is one 256 x 256 matrix product per rotated layer).
   FALSIFIED if larger.

Decision rule: the winner is the arm with the lower final validation loss, recorded in DECISIONS.md. If the difference is below
0.02 nats, the simpler arm (no rotation, SIMPLE_FIRST) wins.

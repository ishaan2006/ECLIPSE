# E016 conclusions: Hadamard rotation on vs off (host-MPS)

Setup as in hypothesis.md: teacher initialization, 4,000 iterations, 0.5 KL + 0.5 CE, ternary g128, same seed and data.

| Arm | Final validation (nats) | Sign agreement with teacher | Zero codes | Seconds per iteration |
| --- | --- | --- | --- | --- |
| No rotation | 1.5304 | 0.979 | 0.293 | 0.42 |
| Hadamard rotation | 1.5535 | 0.788 | 0.076 | 0.49 |

Predictions:
1. FALSIFIED. The rotation arm is higher by 0.023 nats, not lower by at least 0.05.
2. FALSIFIED. The rotation arm's sign agreement is 0.788 against 0.979 without rotation, lower, not higher by 0.01.
3. HOLDS. Time ratio 0.49 / 0.42 = 1.14, under 1.5.

Decision: the gap (0.023 nats) is above the 0.02 threshold, so the lower validation loss wins: no rotation.
Under the decision rule, the no-rotation arm is the E016 winner. The export (P4-T07) uses no rotation.

Interpretation: the Hadamard arm's sign agreement and zero fraction are very different from the no-rotation arm's. Rotating the
weights before quantization moves the ternary codes away from the teacher's sign pattern (zero fraction 0.08 against 0.29), so
the rotated student starts from a different quantized function. Four thousand iterations at a low learning rate are not enough to
recover it. Caveats: one seed, one budget (about 33 M tokens), w2 not rotated (input 640), and a 6-layer model where the
rotation dimension is only 256. The result does not show that rotation fails at larger budgets or dimensions.

Note on sign agreement: the teacher-initialized student keeps 0.98 sign agreement, far above the Bonsai reference (0.70 to 0.76)
because it starts from the teacher's weights and trains only 4,000 steps. The comparison with Bonsai is therefore not like-for-like.

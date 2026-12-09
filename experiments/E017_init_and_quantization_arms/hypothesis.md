# E017 hypothesis: distillation plus QAT vs QAT from scratch vs post-training quantization (PyTorch MPS, host)

Written before the E017 runs (manual 10.2). Labels: [host-MPS]. Arm (c) is the E016 "rotation none" run, reused, not rerun.

Shared: ternary g128 layers (wq, wk, wv, wo, w1, w2, w3), straight-through quantizer, embeddings full precision,
no Hadamard rotation (rotation is decided by E016 for the export, see DECISIONS.md), same validation windows, same seed 0,
same batch size 32 x 256 tokens, same number of training iterations where training happens (4,000 = 32.8M tokens).

Arms:
- (a) PTQ: teacher weights quantized once, no training (0 iterations). Its validation loss is the quantization damage.
- (b) QAT from random initialization: random weights, cross entropy only, 4,000 iterations, peak learning rate 1e-3
  and minimum 1e-4 (the teacher's schedule, because random init needs the larger rate; this favours arm b).
- (c) Distillation plus QAT from the teacher: 0.5 KL + 0.5 cross entropy, 4,000 iterations, peak 3e-4, minimum 3e-5
  (identical to E016 "none").

Predictions (final validation loss in nats):
1. Arm (a) PTQ is above 2.5 nats. FALSIFIED if arm (a) is 2.5 or lower.
2. Arm (c) is at most 2.0 nats. FALSIFIED if arm (c) is above 2.0.
3. Arm (c) is lower than arm (b) by at least 0.30 nats. FALSIFIED if the gap is below 0.30 nats.
4. Arm (c) is lower than arm (a) by at least 0.5 nats. FALSIFIED if the gap is below 0.5 nats.

Decision rule: the winner is the arm with the lowest final validation loss among trained arms at equal size and tokens.
If arm (b) beats arm (c), the Stage 2 student initialization changes to random for P4-T07 (recorded in DECISIONS.md).

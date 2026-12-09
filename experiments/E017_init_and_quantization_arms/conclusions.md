# E017 conclusions: initialization and quantization arms (host-MPS)

| Arm | Training | Final validation (nats) | Sign agreement with teacher |
| --- | --- | --- | --- |
| (a) PTQ of teacher | none | 5.1943 | 1.000 (signs copied from teacher) |
| (b) QAT from random init | cross entropy, 4,000 iterations, peak 1e-3 | 1.9499 | 0.500 (not meaningful: unrelated init) |
| (c) distillation + QAT from teacher | 0.5 KL + 0.5 CE, 4,000 iterations, peak 3e-4 | 1.5304 | 0.979 |

Predictions:
1. HOLDS. PTQ 5.19 nats, above 2.5.
2. HOLDS. Arm (c) 1.53 nats, at most 2.0.
3. HOLDS. Arm (c) is 0.42 nats lower than arm (b), above the 0.30 threshold.
4. HOLDS. Arm (c) is 3.66 nats lower than arm (a), above 0.5.

Winner by validation loss: arm (c), teacher initialization with distillation. The Stage 2 export (P4-T07) uses this initialization.

Caveats: arm (b) had a higher learning rate (1e-3) than arm (c) (3e-4), chosen to help random init; a larger budget could narrow
the gap, which this experiment does not test. The sign-agreement value for arm (b) is near chance (0.50) because its initialization is
unrelated to the teacher, so it says nothing about quality. Arm (c) was run without rotation (see DECISIONS.md).

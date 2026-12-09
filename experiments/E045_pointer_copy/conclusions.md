# E045 conclusions [host]

All numbers are `[host]`, selection split (133 rows), raw greedy generation without result injection, single seed.

| Arm | Answer-correct rows | Paired b / c vs baseline | One-sided sign p | Syntax-valid rows | Selection bot loss | Wrong expression-digit positions (teacher-forced, of 708) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (frozen student) | 76 | N/A | N/A | 129 | 0.3039 | 61 |
| Control (uniform set-membership boost, trained) | 74 | 3 / 5 | 1.000 | 129 | 0.3036 | 58 |
| Pointer head | 84 | 13 / 5 | 0.048 | 128 | 0.2894 | 38 |

Falsification checks (from hypothesis.md): (1) b - c = 8 >= 5 and p = 0.048 < 0.1, not falsified; (2) syntax-valid 128 >= 127 and bot loss fell 0.0145 nats, not falsified; (3) pointer beats control by 10 rows (>= 3), not falsified. The hypothesis survives.

Interpretation: the uniform control, which has the same gate, scale and training, does not help (74/133), so the gain is attributable to source selection, not to extra gate training. Teacher-forced wrong digit positions dropped from 61 to 38 (37%). The p-value is modest (0.048 with 18 discordant rows), the run has one seed, and the margin is selection-split only, so this is evidence to continue, not a result to report as a final gain. One more syntax-invalid row (128 vs 129) is within the gate but should be watched.

Not done, by design: the 150-row arithmetic eval, old 45-token eval, story validation loss, integer/QAT export of the head (it uses a float softmax and a scatter with no calculator kernel yet), and additional seeds. Next step if continued: repeat with 3 seeds on the selection split, then one-time 150-row evaluation, then design an integer pointer kernel.

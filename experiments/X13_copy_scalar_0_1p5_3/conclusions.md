# X13 conclusions [host]

Hypothesis held (not falsified). Correct rows of 133, E039 constrained shipped mode, selection split:

| copy scalar | correct / 133 | class A (literal) | class D (structure) |
|---|---|---|---|
| 0 | 94 | 13 | 14 |
| 1.5 (no-op) | 111 (reproduces E039/E045) | 7 | 6 |
| 3 | 106 | 13 | 5 |

- Removing the boost costs 17 rows (falsifying line was a loss of fewer than 10). The copy boost carries 17 of 133 rows (12.8 percentage points); without it the constrained decoder still reaches 94/133, well above the unconstrained 76/133 baseline, so the number constraint carries most of the rest.
- At scalar 0, class A (literal errors) and class D (operator/structure errors) both roughly double (A 7 to 13, D 6 to 14).
- At 3, loss is 5 rows (within the predicted 6), driven by class A literal errors (7 to 13); class D unchanged. The 1.5 value is at a peak between 0 and 3 on this split; E045 already showed the same 3.0 result (106) and 0.5/1.0/2.0 give 98/106/109.
- Run is deterministic; no repeats beyond E045's. No fallback decisions in any run (0 of about 1000 span decisions).

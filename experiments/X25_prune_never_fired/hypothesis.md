# X25 hypothesis [host]

Written before the run. Baseline: 76 of 133 selection rows correct on the raw decode path (O1).

Question: Are neurons that never fired on the 133 rows removable? Arm: zero those neurons in the final code (per layer and expert).

Reasoning: Never-fired is defined on the same deterministic greedy decode that is then scored, so zeroing them cannot change any output.

Prediction: exactly 76 of 133. Falsified if the arm scores anything other than 76 (that would mean the collection and the scoring runs differ).

# X26 hypothesis [host]

Written before the run. Baseline: 76 of 133 selection rows correct on the raw decode path (O1).

Question: Are neurons that fire on every routed token (final code > 0) load-bearing? Arm: zero them.

Reasoning: Always-on neurons act like a learned bias and carry real signal; removing them hurts, if any exist.

Prediction: score is 76 if no always-on neurons exist, otherwise 66 or fewer of 133. Falsified if neurons are zeroed and the arm scores 67 or more.

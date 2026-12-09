# X17 hypothesis [host]

Written before the run. Baseline: 76 of 133 selection rows correct on the raw decode path (O1).

Question: Does the [0,255] clamp ever bind on these rows? Arm: skip the clamp, keep rounding.

Reasoning: Codes above 255 (activation above 4.0) are rare, so output is almost unchanged.

Prediction: 73 to 79 of 133 correct. Falsified if the arm scores outside 73 to 79.

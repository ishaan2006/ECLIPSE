# X18 hypothesis [host]

Written before the run. Baseline: 76 of 133 selection rows correct on the raw decode path (O1).

Question: How sensitive is accuracy to k at inference, with weights trained at k = 32? Arms: k = 8, 16, 24, 32, 48, 64 (every FFN bank).

Reasoning: Accuracy peaks at the trained k = 32 and falls off on both sides; k = 32 reproduces 76.

Prediction: k = 32 scores 76, k = 8 scores 50 or fewer, and no other k scores 80 or more. Falsified if any other k scores 80 or more, or k = 8 scores above 50.

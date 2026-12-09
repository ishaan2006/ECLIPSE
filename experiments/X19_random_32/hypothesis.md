# X19 hypothesis [host]

Written before the run. Baseline: 76 of 133 selection rows correct on the raw decode path (O1).

Question: Does which neurons win matter, or only how many? Arms: 32 random neurons among the nonzero ones instead of top-k, seeds 1, 2, 3.

Reasoning: Random selection keeps weak neurons and drops the strong ones; accuracy collapses.

Prediction: all three seeds score 40 or fewer of 133. Falsified if any seed scores 60 or more of 133.

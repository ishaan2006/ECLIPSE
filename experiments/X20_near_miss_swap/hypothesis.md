# X20 hypothesis [host]

Written before the run. Baseline: 76 of 133 selection rows correct on the raw decode path (O1).

Question: How fragile is the winner set? Arms: replace the 1, 2, 4, 8 weakest of the 32 winners with the next-ranked neurons outside the top 32.

Reasoning: Near-miss neurons are weak, so small swaps cost little and the loss grows with the swap size.

Prediction: swap 1 scores 70 or more, and swap 8 scores no more than swap 1. Falsified if swap 1 scores below 60, or swap 8 scores above swap 1.

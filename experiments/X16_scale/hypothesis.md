# X16 hypothesis [host]

Written before the run. Baseline: 76 of 133 selection rows correct on the raw decode path (O1).

Question: Is the FFN output scale load-bearing? Arms: clamped codes multiplied by 0.5, and by 2.

Reasoning: Mis-scaling the FFN branch relative to the residual stream hurts in both directions.

Prediction: both arms score 72 or fewer of 133. Falsified if either arm scores 74 or more of 133.

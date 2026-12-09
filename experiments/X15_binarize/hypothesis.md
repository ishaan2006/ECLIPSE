# X15 hypothesis [host]

Written before the run. Baseline: 76 of 133 selection rows correct on the raw decode path (O1).

Question: Does the student need graded FFN activation magnitudes, or only which neurons fire? Arm: after the clamp, every nonzero code becomes 255.

Reasoning: Binarizing destroys magnitude information that down-projection weights were trained on; the answer count falls well below baseline.

Prediction: 40 to 60 of 133 correct. Falsified if the binarize arm scores 70 or more of 133.

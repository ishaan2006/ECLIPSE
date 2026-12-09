# X31 hypothesis: digit code overlap across layers [host]
Question: Do digit codes overlap between class A (failing) and passing rows?
Prediction: Differentiating overlap occurs in early layers; mean Jaccard of winning neuron sets between correct and failing digit representations is < 0.50 in Layer 0 and Layer 1.
Falsified if: Mean Jaccard in Layer 0/1 is >= 0.75.

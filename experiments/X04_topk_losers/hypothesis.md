# X04 hypothesis: neurons that lose every top-32 contest [host]

Same run as X01. Pre-mask nonzero = pre_mask_nonzero_count; selected = selected_count (actual top-32 membership).
Loser neuron = pre_mask_nonzero_count > 0 and selected_count == 0.

Prediction: loser neurons are fewer than 10% of 6,144 (under 614), while more than 50% of all (neuron,row) pairs that are
nonzero before the cut are removed by the cut.
Falsifying numbers: loser neurons >= 614, or cut share of nonzero pairs <= 50%.

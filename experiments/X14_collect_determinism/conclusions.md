# X14 conclusions [host]

Hypothesis supported on all three numbers. Two mps runs on identical input: every integer counter identical (0 differing
entries), max relative float difference 0.0. CPU vs mps: 2 integer entries differ, both pre_mask_nonzero_count off by 1
(layer 3 expert 2 neuron 202: mps 1339, cpu 1340; layer 5 expert 3 neuron 217: mps 1052, cpu 1053); activation, selection,
boundary and routing counts identical; total activation difference 0 of 1,075,392. Max relative float difference 1.08e-05.
Top-k selection and routing are stable across devices here; only near-zero pre-activations flipped.
Caveat: one input, one checkpoint. topk(sorted=False) ties were not inspected.

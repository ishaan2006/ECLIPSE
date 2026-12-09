# X14 hypothesis: collection determinism [host]

Setup: collect the same 133-row input (a) twice on mps, (b) once on cpu. Compare every integer counter and the bank
opportunities per neuron (exact equality), and float sums with exact equality as well as relative difference.

Prediction: the two mps runs match exactly in every integer counter. CPU vs mps differs in at least one integer counter
(float rounding flips some top-k or quantization boundaries) but by less than 0.1% of total activation_count.
Falsifying numbers: any integer-counter difference between the two mps runs; or CPU vs mps all integer counters equal;
or CPU vs mps total activation_count difference of 0.1% or more.

# X02 hypothesis: per-neuron firing rates over 6,144 neurons [host]

Same run as X01. Rate = activation_count / the neuron's bank_opportunities (eligible routed rows).
dead = activation_count 0. rare = 0 < rate <= 1%. always-on = rate >= 99%.

Prediction: dead neurons are fewer than 10% of 6,144 (under 614); always-on neurons are fewer than 1% (under 62).
Falsifying numbers: dead >= 614, or always-on >= 62.

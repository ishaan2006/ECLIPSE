# E019 conclusions (host)

- Bonsai's signs agree with the base model in about 75 % of weights. Naive rounding agrees by construction.
- Bonsai is about twice as far from the base weights as naive rounding (relative error 1.16 vs 0.61). Consistent with
  weights optimised for the model's output, not for matching the base weights.
- Flips concentrate on small-magnitude weights, the signature of error-compensating rounding (GPTQ/OBS-like).
- Limits: a single base model pair; weight-space only, no evaluation of Bonsai's outputs; the calculator relevance is
  indirect (informs the ternary student design in P4).

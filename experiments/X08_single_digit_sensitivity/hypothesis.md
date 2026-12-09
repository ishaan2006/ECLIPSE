# X08 hypothesis: which banks track a single changed digit? [host]

## Question
Which FFN banks track a single changed digit in the operand?

## Planned change
Compare internal bank activations and routing shares when exactly one digit of one operand is perturbed.
Inputs:
1. Exact user prompt pair: "351+905" versus "351+904" (anecdote pair, n=1).
2. Distribution set: 20 pairs of 3-digit additions where operand 2 differs by 1 in the units digit.
Both evaluated under shipped unconstrained greedy decoding with `<calc>` runtime injection.

## Prediction
Perturbing a single digit produces localized, minimal routing variation across layers (mean routing TV < 0.10 across all layers), with neuron activation count differences affecting fewer than 5% of neurons (fewer than 307 of 6,144 neurons).

## Falsifying number
Falsified if maximum layer routing TV exceeds 0.25 (meaning a single unit-digit perturbation drastically disrupts global routing).

## Baseline & Checkpoint
Shipped student checkpoint `build/S3-T19b/student_best.pt`. Shipped unconstrained decode mode.

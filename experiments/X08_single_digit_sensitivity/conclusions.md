# X08 conclusions [host]

## Summary
- Anecdote pair ('351+905' vs '351+904'):
  - Routing TV by layer: L0: 0.0385, L1: 0.0385, L2: 0.0769, L3: 0.0000, L4: 0.0000, L5: 0.0000
  - Differing activation neurons: 1276 of 6,144 (20.77%)
- Distribution set (20 single-digit perturbation pairs):
  - Routing TV by layer: L0: 0.0092, L1: 0.0209, L2: 0.0333, L3: 0.0140, L4: 0.0162, L5: 0.0196
  - Mean routing TV across layers: 0.0189 (max 0.0333)
  - Differing activation neurons: 4426 of 6,144 (72.04%)

## Hypothesis Verdict
Hypothesis predicted localized routing variation (mean TV < 0.10, falsified if max TV > 0.25) and differing neurons < 5% (307).
Result:
- Routing TV: mean TV is 0.0189 (max 0.0333). Confirmed: routing is stable and does not suffer global disruption from single-digit changes.
- Differing neurons: 4,426 of 6,144 (72.04%) had count differences across 20 pooled pairs. The < 5% prediction was FALSIFIED: while routing is stable, fine-grained activation counters across the network shift diffusely with operand changes.
Verdict: PARTIAL (Routing stability confirmed, strict < 5% neuron count falsified).
Perturbing a single digit produces bounded, localized routing shifts, but fine-grained activations shift diffusely.

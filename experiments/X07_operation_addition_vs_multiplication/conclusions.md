# X07 conclusions [host]

## Summary
- Anecdote pair ('13 plus 29' vs '13 times 29'):
  - Routing TV by layer: L0: 0.1988, L1: 0.1103, L2: 0.4289, L3: 0.1125, L4: 0.1255, L5: 0.1001
  - Top differentiating banks: layer:2/routed:2 (diff: +0.4289), layer:2/routed:1 (diff: -0.3012)
- Distribution set (20 operand pairs under 'plus' vs 'times'):
  - Routing TV by layer: L0: 0.0786, L1: 0.0825, L2: 0.2505, L3: 0.0683, L4: 0.1361, L5: 0.0854
  - Peak layer routing TV: 0.2505 at Layer 2
  - Top differentiating banks across 20 pairs: layer:2/routed:2 (+0.2505), layer:2/routed:1 (-0.1258)

## Hypothesis Verdict
Hypothesis predicted peak layer TV > 0.15 between addition and multiplication sets (falsified if <= 0.05).
Result: peak layer TV is 0.2505 (Layer 2).
Verdict: CONFIRMED.
The operation token causes substantial routing divergence especially in Layer 2.

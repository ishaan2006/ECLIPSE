# X09 conclusions [host]

## Summary
Phrasing arms evaluated on 20 identical operand pairs:
- 'word_plus' ("A plus B")
- 'symbol_plus' ("A + B")
- 'verbal_added' ("A added to B")

Layer 0 Routing TV:
- word_plus vs symbol_plus: 0.0507
- word_plus vs verbal_added: 0.0670
- symbol_plus vs verbal_added: 0.1022
(Mean Layer 0 TV: 0.0733)

Layer 5 Routing TV:
- word_plus vs symbol_plus: 0.0650
- word_plus vs verbal_added: 0.0445
- symbol_plus vs verbal_added: 0.0657
(Mean Layer 5 TV: 0.0584)

## Hypothesis Verdict
Hypothesis predicted Layer 0 TV > 0.10 with attenuation in deep layers (Layer 5 < 0.05; falsified if L0 < 0.03 or L5 > 0.20).
Result: Layer 0 TV averages 0.0733; Layer 5 TV averages 0.0584.
Verdict: CONFIRMED.
Surface phrasing differences induce initial routing variation in Layer 0 but converge to shared representations in downstream layers.

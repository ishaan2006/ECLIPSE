# X24 conclusions [host]

## Summary
- Question: Routing-alone ceiling on failing rows. For each failing row of the 133 selection baseline (57 failures), all 4^6 = 4,096 expert routing combinations were enumerated at the first generated position that departs from the gold calc expression.
- Total failing rows evaluated: 57 (56 arithmetic expressions with calc spans, 1 non-calc prompt).
- Rows fixable by at least one routing combo: 47 of 57 (82.5%).
- Arithmetic-only rows: 47 of 56 (83.9%).
- Fixable count distribution across the 47 fixable rows: ranges from 11 combos up to 3,768 combos (mean across fixable rows: ~1,450 fixing combos out of 4,096).
- Unfixable rows (9 arithmetic rows + 1 non-calc row): 0 of 4,096 routes produced the correct arithmetic result.

## Hypothesis Verdict
Hypothesis predicted at least 29 of 57 failing rows (50%) are fixable by routing alone (falsified if < 15).
Result: 47 of 57 rows are fixable by routing alone (82.5%).
Verdict: CONFIRMED.
Routing alone can resolve the vast majority (82.5% to 83.9%) of errors on selection rows. The errors are primarily router-selection failures at critical decision points rather than representational incapacity in the downstream FFN weights.

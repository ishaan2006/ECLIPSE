# X24 hypothesis [host]
Question: routing-alone ceiling. For each failing row of the 133 (baseline 57 failures), find the first generated position that departs from the gold calc expression (aligned at the first <calc> token). At that single position enumerate all 4^6 = 4096 expert combos (one per layer); other positions stay native; decode the rest greedily; the row counts as fixable if any combo gives the correct result.
Prediction: at least 29 of 57 failing rows (50 percent) are fixable by routing alone.
Falsified if fewer than 15 of the failing rows are fixable.

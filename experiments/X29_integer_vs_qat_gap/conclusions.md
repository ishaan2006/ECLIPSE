# X29 conclusions

Results (shipped decode mode, 133 selection rows, shipped checkpoint 2d441a07...):
- QAT 110/133 correct [host]; integer 107/133 [host-int]. Signed gap = 3 rows. Paired: both correct 106, QAT only 4, integer only 1, both wrong 22. McNemar exact two-sided p = 0.375; the gap is not statistically distinguishable from zero.
- `integer_parity_cli gap` exit 0 (complete), `e044_gate: run` (gap 3 >= 3, exactly at the threshold).
- Generated tokens differ on 27 of 133 rows [host-int]; 431 differing token positions in total (position-wise, with length differences counted; one early divergence shifts all later tokens, so this overstates independent disagreements).

Hypothesis check:
1. Gap below 3 (skip): **wrong**. Gap is exactly 3, the gate opens.
2. 1 to 20 rows differ: **wrong**. 27 rows differ.
3. At most 8 discordant rows: held (5).

Caveat: the gate sits on its boundary and depends on the shipped decode mode; a one-row change in either backend flips it. The raw (no-constraint) decode was not run.

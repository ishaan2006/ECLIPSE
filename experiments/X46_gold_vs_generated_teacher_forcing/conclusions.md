# X46 conclusions [host]

- 132 of 133 rows have a gold calc span (the remaining row is a failing row with no calc span; excluded). 76 passing, 56 failing in the span set.
- P1 HELD: 48 of 56 failing rows (0.857; 48 of 57 = 0.842 if the spanless row counts as no error) have at least one teacher-forced argmax error in the gold expression. Threshold was 40 rows / 70%.
- P2 HELD, barely: passing-row teacher-forced expression-token accuracy 0.9816 against threshold 0.98 (10 of 76 passing rows still have a teacher-forced error). Failing-row accuracy 0.8337.
- Reading: most failures are local wrong predictions given correct history, not compounding drift; 8 failing rows are fine under gold history and fail only through their own free-running history. Single checkpoint, single run, argmax only.

# R1P-RUN (plan section 4 R1')
Goal: one training arm with the training context matched to runtime injection, chosen from R1P-ANALYSIS. Same protocol as E040a: 300 iterations, selection on 133 rows, paired b/c keep rule, drift guard, overfit monitor. Hypothesis committed first (remove DRAFT). Size-matched control not needed (no size knob).
Acceptance: experiments/R1prime_run/ results and verdict; make -C tests fast passes. needs_gpu=1.

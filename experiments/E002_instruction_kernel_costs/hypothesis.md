# Hypothesis (written AFTER the first runs; treat as retrospective)

Honesty note: the protocol asks for the hypothesis before running. It was NOT done that way. The predictions below
were written after the third build's results were already in results.csv, so they are post-hoc and do not count as
a test. Two earlier builds were invalid: clang folded the add8 loop into a constant (see conclusions.md), and the
second build hit a backend crash. A pre-registered repeat is needed before any prediction here can be called
confirmed.

Predictions (the falsification number is in brackets):
- 8-bit add costs less than 24-bit add per operation [add8 per-op cycles < add24 per-op cycles].
- 32-bit add costs more than 2x the 24-bit add per operation, because it needs library calls [add32 > 2 x add24].
- 8x8 multiply via `MLT` would cost about 8 cycles plus the loop; clang emits a multiply library call instead
  [if the mul8 assembly contains `mlt`, the prediction that clang uses MLT holds].

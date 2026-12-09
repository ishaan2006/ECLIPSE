# E040A-RUN (plan section 4 E040a; section 6 rules)
Goal: one arm: error-gated loss L' = L + lambda * CE[tokens where student argmax != target], lambda in {0.5} (run 1.0 only if 0.5 is inconclusive and report both as separate rows).
Setup: from the incumbent checkpoint, 300 iterations at 0.25x the E036 learning rate, shifts frozen, selection every 50 iterations on the 133 rows, shipped (E039 constrained) decode mode. Paired vs incumbent: b - c >= 5 and one-sided sign test p < 0.1 to keep.
Also the drift guard (45-token <= 3.858, story <= 4.239, syntax >= 98%) and the overfit monitor (probe read via F52 monitor only). Random size-matched control if an intervention changes size (none here).
Use tools: O40 noise floor (replicates), O35 curves, F80 clamp tracker, O32 loss mask. Hypothesis first (remove DRAFT from experiments/E040a/hypothesis.md, commit).
Acceptance: results.csv, summary.md, verdict.md in experiments/E040a/; make -C tests fast passes.
Mark GPU slot: needs_gpu=1 (training).

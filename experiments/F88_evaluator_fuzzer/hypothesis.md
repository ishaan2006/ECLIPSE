# F88 evaluator fuzzer hypothesis

Hypothesis [mine]: the independent bounded big-int/rational oracle agrees with the reference calculator evaluator across the fixed seeded campaign, and detects and shrinks planted arithmetic or boundary faults.

Falsifier: any unexplained reference/oracle disagreement, failure to detect a planted fault, failure to persist a counterexample, or violation of declared time and expression-size bounds.

Acceptance fixtures are synthetic only. No selection, probe, or final-eval rows are read.

# F125 teacher failure and confidence browser hypothesis

Hypothesis [mine]: the browser will expose teacher checkpoint, split, decode mode, raw margin and its definition, plus evaluator evidence; low-margin flags follow the declared strict threshold, while final-eval examples stay hidden or inspection-only and can never be training targets.

Falsifier: counts disagree with recorded rows, confidence flags differ from the frozen rule, evidence conflicts with the correctness label, protected rows leak into training targets, or browser output omits provenance.

Acceptance fixtures are synthetic and do not load the 150-row evaluation split.

# O8 training-coverage lookup hypothesis

Hypothesis [mine]: extending the current lookup with exact-expression, ordered-operand, category and fingerprint levels will return exact counts on a synthetic fixture that distinguishes otherwise identical template/operator/length rows.

Falsifier: any reported count differs from the fixture's independently enumerated rows, or a missing training file is reported as zero coverage rather than unknown.

This is a tool acceptance hypothesis, not a claim about model performance. No selection, probe, or final-eval rows are read.

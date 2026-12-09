# O38 verified dream generator hypothesis

Hypothesis [mine]: only evaluator-verified, nonduplicate, nonleaking candidate expressions are emitted, and every sampled batch is refused unless replay rows satisfy ceil(70% of row occurrences).

Falsifier: a wrong answer, evaluator error, duplicate, or declared held-out expression is emitted, or any below-quota batch passes.

Acceptance fixtures are synthetic only; generation does not read prompt splits or launch training.

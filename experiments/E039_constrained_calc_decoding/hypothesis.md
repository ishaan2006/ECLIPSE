# E039 constrained `<calc>` decoding hypothesis

Status: committed before implementation and measurement.

On the frozen 133-row arithmetic selection split, restricting digits inside `<calc>` to prefixes of numbers in the user turn or the preregistered constant set will improve exact arithmetic answers over the incumbent shipped-mode greedy decoder. The hypothesis is falsified if the constrained mode yields fewer than five net paired wins (`b - c < 5`) or a one-sided paired sign-test p-value of at least 0.1. The expected selection score is 100–110 correct rows, up from the recorded v2 baseline of 76/133 [host].

The only proposed change is runtime token filtering between `<calc>` and `</calc>`; there is no training or weight change. A no-allowed-token step falls back to the unconstrained argmax and is counted. Selection is limited to the fixed 133 rows. The 150-row arithmetic eval and old eval are opened once, and only if this candidate passes both selection gates.

For a kept candidate, the no-regression checks are old 45-token eval loss <= 3.858, story validation loss <= 4.239, and arithmetic syntax >= 98%. All host metrics are labelled `[host]`; no calculator or CEmu claim is made.

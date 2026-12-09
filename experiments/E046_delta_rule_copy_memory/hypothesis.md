DRAFT

# E046: delta-rule keyed copy memory

## Hypothesis and provenance

[paper: 11] A small fast-weight matrix written during the forward pass can store prompt digits as key-value pairs and retrieve the matching digit at expression positions. The key is the digit index within the number plus the number index; the value is the digit embedding.

## Gate

[paper: 08] Run only if D2 finds no copy head in either attention-on-probes or the weight-only finder, **or if E041b fails**. If D2 finds a copy head, E046 is dropped unless E041b fails. The E041b failure path is included because plan section 4 explicitly permits E046 then.

## Ceiling and cost order

[mine] Establish the **offline ceiling first** with the keyed-memory simulator before any calculator kernel work. Estimate cycle cost with `compiler/estimate_kernel_cycles.py` before implementation; label the result as an estimate. A new kernel is downstream of the offline ceiling and acceptable cycle estimate.

## Prediction

[mine] High ceiling on class A, with high engineering cost; this is the last resort before E041.

## Kill criterion

[mine] Kill if the cycle estimate is too high, or if E041b already closes the gap. The common experiment gate also applies: do not keep a candidate that fails `b - c >= 5` with one-sided sign-test `p < 0.1` or breaches no-regression limits.

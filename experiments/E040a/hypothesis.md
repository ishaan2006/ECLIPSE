# E040a error-gated loss — [v2]

## Prediction

Starting from the E036 incumbent checkpoint, adding `0.5 * CE` averaged over unmasked tokens where the student's argmax differs from the target will improve shipped-mode selection accuracy by 3 to 8 rows, with some overlap with the E039 constrained runtime. This is one loss change, run for 300 iterations at 0.25x the E036 learning-rate schedule, with power-of-two shifts frozen and selection checks every 50 iterations on the fixed 133 rows.

## Kill criterion

Kill if paired selection gain `b - c < 5`, one-sided sign-test `p >= 0.1`, or any drift guard fails: 45-token loss > 3.858, story loss > 4.239, syntax < 98%. Probe access is limited to the F52 monitor path and is not a selection input.

## Verification and limits

Selection compares candidate and incumbent on identical rows with the E039 constrained shipped decode mode. O40 reports replicate noise; O35 tracks fixed-probe token correctness through the monitor path; F80 tracks clamp diagnostics; O32 verifies that injected `<calc>` result tokens and padding remain outside the loss mask. The 150-row eval is not read for selection. No run has been performed.

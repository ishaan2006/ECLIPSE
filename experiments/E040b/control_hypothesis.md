# E040b random control: shuffled token weights

Label: [mine]. This control starts from the same E039 constrained shipped incumbent and follows the same 300-step schedule, data sequence, 0.25x E036 learning rate, frozen shifts, n=3 history counts, and floor 0.2 as the E040b treatment. At each update, shuffle the computed token-weight values among target positions with an independent fixed-seed RNG. This preserves the per-batch weight multiset and total weighting budget while removing its alignment to repeated n-grams.

Prediction: [mine] shuffled weights will not improve over the incumbent and will be no better than the aligned E040b treatment. The control is falsified if it passes the standard paired gate against the incumbent or beats the aligned treatment on selection.

The control uses the same 133 selection rows and E039 constrained shipped mode. It does not read the probe split or 150-row eval.

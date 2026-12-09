# Next lever after E038–E041 gates

E038c found only 61 unique wrong expression-digit positions `[host]`, so the digit direction is below the plan's 100-position reliability threshold. Its split-half cosine ranged from 0.286 to 0.452, and the top two layers held 41.1% of summed direction norm `[host]`. This is unstable and diffuse; E039's counterfactual loop-direction edit also failed every paired selection gate.

E038e found a layer-3 attention match to an earlier prompt digit at 31.1% of wrong digit positions versus 71.9% of right positions `[host]`, a 40.7 percentage-point gap. The copy gate remained high on both groups (0.985 wrong, 0.948 right) `[host]`. This points toward a copy mechanism problem rather than one localized MLP direction.

The two unstarted options from E038 plan section 6 are:

1. A pointer-style copy for digits inside `<calc>`, so the model selects the next digit in sequence instead of boosting any token that appears in the context.
2. Training data with more varied digit lengths, to teach reliable copying across numbers with different lengths.

Neither option is started here. E040a is blocked by the failed k gate, E040b is not triggered because E039 was not kept, and E041 is not triggered because fewer than two edits passed on their own.

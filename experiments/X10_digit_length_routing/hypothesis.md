# X10 hypothesis: does routing or saturation shift with number length?

## Planned change
No weights change. For each digit length 1 to 5, 20 prompts of the form "A + B" (two numbers of that length, fixed
seed) are decoded greedily (shipped, unconstrained). One observatory run per length (20 sequences each). Noise floor:
the 1-digit and 5-digit sets are each split into two halves of 10 prompts and collected separately.

## Prediction
[host, mine] Routing shifts with length. Metric: per layer, total variation (TV) distance between the expert-share
vectors (share of bank opportunities per routed expert) of the 1-digit and 5-digit runs. Saturation rate = saturation_count / activation_count per layer.
Prediction: for at least one layer, TV(1 vs 5) is more than 2x the larger of the two split-half TVs, and the
all-layer saturation rate at 5 digits differs from 1 digit by more than the split-half difference.

## Kill criterion
Falsified (no length effect on routing) if for every layer TV(1 vs 5) <= 2x the split-half noise floor for that layer. Same rule for saturation. Class A digit-drop failures on long numbers are noted from the reply text but not scored here.

## Baseline
1-digit run is the baseline. Checkpoint `build/S3-T19b/student_best.pt`.

## Split and decode mode
No dataset split read; prompts synthesized with seed 20261114. Decode: shipped, unconstrained, greedy. n=20 prompts per length.

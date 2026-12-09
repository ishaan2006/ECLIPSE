# X06 hypothesis: is neuron silence fixed or prompt-dependent?

## Planned change
No weights change. Ten distinct arithmetic prompts (style of the selection rows, ste style, one user turn) are decoded
greedily in the shipped runtime-injection mode (unconstrained, `<calc>` result injection). Each prompt+reply token
sequence is collected as its own observatory run (adapter `stage3-sequence`), plus one pooled run of all ten.
A neuron is silent in a run if it had at least one opportunity and zero activations.

## Prediction
[host, mine] Silence is mostly prompt-dependent, not a fixed prunable set. Each single prompt has only about 20 to 40
positions, so each run has many silent neurons by chance. Prediction: the count of neurons silent in all 10 runs is
below 60% of the mean per-run silent count.

## Kill criterion
Falsified (silence is fixed) if |silent in all 10| / mean |silent per run| >= 0.80. Between 0.60 and 0.80 is reported
as inconclusive. The pooled-run silent set (never fires over all ten prompts together) is reported as the upper bound
on what could be called prunable from this data; with n=10 prompts it is a lead, not proof.

## Baseline
No baseline model change. Reference numbers: per-run silent counts, mean pairwise Jaccard of silent sets, pooled silent
count. Checkpoint `build/S3-T19b/student_best.pt` (sha256 2d441a07...).

## Split and decode mode
No dataset split is read. Prompts are newly written, not selection or eval rows. Decode mode: shipped, unconstrained,
greedy.

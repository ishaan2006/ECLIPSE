# X06 conclusions [host]

Hypothesis (silence mostly prompt-dependent; intersection/mean < 0.60) was confirmed, not falsified.

- Mean silent neurons per single-prompt run: 3031.5 of 6144 (runs are only 23 to 51 positions).
- Silent in all 10 runs: 493. Ratio to mean: 0.163 (falsifying line was >= 0.80). Silent in any run: 5015.
- Mean pairwise Jaccard of silent sets: 0.531.
- Pooled run (10 prompts, 314 positions together): 755 of 6144 neurons (12.3%) never fire. This is the only candidate
  for a "prunable" set from this data, and 314 positions is a very small sample, so it is a lead, not a pruning list.
- `pooled_subset_of_intersection` is false only because a routed bank with zero opportunities in a run is unobserved
  (not silent) in that run; the pooled set is not a subset of the per-run intersection for that reason.

Caveat: per-prompt silence is dominated by sequence length and routing (which experts the prompt reaches), so most single-prompt silence reflects unvisited experts, not dead neurons. n=10 prompts.

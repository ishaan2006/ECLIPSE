# RUN_LOG (3-line summary per experiment, orchestrator-maintained)

Format: experiment, verdict, selection b/c, incumbent score.

- (no experiment closed in this swarm session yet). E039 is the first; its verdict waits for the drift guard and the probe baseline.
- E039 (spec constants, `experiments/E039_spec_constants_v3`), verdict KEEP: selection 111/133 vs 76/133 incumbent, b=35, c=0 (net +35, one-sided p 2.91e-11), 0 fallback decisions [host]. Overfit monitor did not trip: probe 9/200 to 42/200 [host].
- E039 incumbent score: 76/133 on selection (pre-E039 shipped runtime injection). The constrained decode (111/133) becomes the incumbent; the brief's "incumbent 111/133" is read as the candidate's score [host].
- E039 drift guard (`experiments/E039_drift_guard`): pass. 45-token loss 3.7820 <= 3.858; story loss 4.1333 <= 4.239; syntax 149/150 (99.33%) >= 98% [host]. Lockout concern: this guard read the 150-row eval (unledgered; see FACTS.md).

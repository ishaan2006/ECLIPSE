# E039 verdict: keep

E039 constrained `<calc>` decoding passes the drift guard and the existing overfit monitor. **Keep** the candidate and make its constrained shipped decoding configuration the incumbent for subsequent Stage 3 experiments.

## Drift guard [host]

All values below are [host] measurements. Both configurations use the same S3-T19b checkpoint; their teacher-forced loss values therefore match. The syntax metric was measured separately under each shipped decoding mode on the authorized arithmetic eval.

| Metric | Limit | Incumbent shipped | E039 constrained shipped | Result |
|---|---:|---:|---:|---|
| 45-token eval loss | <= 3.858 | 3.7819699423 [host] | 3.7819699423 [host] | pass [host] |
| Story validation loss | <= 4.239 | 4.1332513392 [host] | 4.1332513392 [host] | pass [host] |
| Arithmetic syntax rate | >= 98% | 98.6667% (148/150) [host] | 99.3333% (149/150) [host] | pass [host] |

Guard result: pass [host]. Complete metric-level values, input hashes, row counts, device, and checkpoint hash are in `drift_guard.json`.

## Overfit monitor [host]

The selection result improved from 76/133 to 111/133, a +26.3 percentage-point change [host]. Frozen F51 probe accuracy improved from 9/200 to 42/200, a +16.5 percentage-point change [host]. The overfit monitor did not trip [host]. This monitor read the frozen probe only through the monitor path; no selection used it.

## Reproduction

From the repository worktree, run:

```sh
/Users/ishaandixit/TIG1/.venv/bin/python -m tools.ffn_observatory.research.monitor_drift_run --assets-root /Users/ishaandixit/TIG1 --output experiments/E039_drift_guard/drift_guard.json --device mps
```

The asset root supplies the ignored checkpoint, tokenizer, and datasets; the output is written in this worktree. The guarded data are fingerprinted in the result file. The 45-token eval used the three existing `*45tok.jsonl` files (45 examples [host]); story loss used 8,140,409 validation tokens [host]; syntax used 150 arithmetic eval rows [host].

Acceptance test: `python -m pytest -q tests/test_s3_observatory_monitor_drift.py` — 4 passed.

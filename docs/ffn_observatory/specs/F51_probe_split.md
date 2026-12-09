# F51 probe split builder [host]

Implementation: `research/probe_split.py`. Acceptance: `tests/test_s3_observatory_probe_freeze.py` and `tests/test_s3_observatory_probe_overlap.py`. Builds held-out probes and rejects overlap with training, selection, and final evaluation identifiers. Selection tools must not read this split.

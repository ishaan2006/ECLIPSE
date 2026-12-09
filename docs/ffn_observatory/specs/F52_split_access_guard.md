# F52 split access guard [host]

Implementation: `research/split_access.py`. Acceptance: `tests/test_s3_observatory_split_access.py`. Enforces split-specific principals; final eval access is exclusively brokered by O47, and probe split is restricted to monitor/final audit roles.

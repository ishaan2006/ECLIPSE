# O47 eval lockout ledger [host]

Implementation: `research/eval_ledger.py`. Acceptance: `tests/test_s3_observatory_eval_ledger.py`. Append-only candidate authorization ledger; one protected 150-row read per frozen final candidate. It is the only path allowed to read the final eval.

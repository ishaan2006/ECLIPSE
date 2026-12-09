# O3 per-position labels [host]

Implementation: `research/positions.py`. Acceptance: `tests/test_s3_observatory_positions.py`. Emits one record per teacher-forced target with gold/predicted ids, correctness only against explicit gold ids, gold and top margins, lexical class spans, and origin. Causal convention is logits at t scoring target t+1. Runtime-origin correctness is null.

# F119 flip-flop row flagger

**Spec:** [`FFN_OBSERVATORY.md`, R119](../architecture/FFN_OBSERVATORY.md#r119-flip-flop-row-flagger)  
**Implementation:** `tools/ffn_observatory/research/flip_flop.py`  
**Acceptance:** `tests/test_s3_f119_flip_flop_flagger.py`

Flags rows with both right and wrong verdicts across at least two matched seed replicates. Missing and unscored runs do not count as flips. Accuracy with and without flagged rows is marked sensitivity-only and cannot replace the full-set gate. `[host]`

Selection-facing records must use the fixed 133-row cohort. Acceptance uses synthetic matched runs and does not load probe or evaluation splits.

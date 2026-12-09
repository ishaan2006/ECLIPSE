# O36 forgetting tracker

**Spec:** [`FFN_OBSERVATORY.md`, R36](../architecture/FFN_OBSERVATORY.md#r36-forgetting-tracker)  
**Implementation:** `tools/ffn_observatory/research/forgetting.py`  
**Acceptance:** `tests/test_s3_o36_forgetting_tracker.py`

Reports category accuracy and gained/forgotten transitions over explicitly supplied development-row categories and checkpoint outcomes. Missing checkpoints break transition intervals; unscored categories remain unknown. `[host]`

Acceptance uses synthetic monitor rows. O36's frozen development probe is monitor-only and is never used for checkpoint selection in this task. No probe split data is loaded.

# F80 INT8 clamp tracker

**Spec:** [`FFN_OBSERVATORY.md`, R80](../architecture/FFN_OBSERVATORY.md#r80-int8-clamp-tracker)  
**Implementation:** `tools/ffn_observatory/research/clamp_tracker.py`  
**Acceptance:** `tests/test_s3_f80_int8_clamp_tracker.py`

Counts stored INT8 endpoint occupancy and, separately, pre-clamp overflow proven by supplied pre-clamp values. Occupancy at an endpoint alone does not mean clipping occurred. `[host]`

Acceptance uses small synthetic code arrays. No training or model checkpoint is loaded.

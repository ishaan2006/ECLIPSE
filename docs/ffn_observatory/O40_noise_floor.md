# O40 noise floor

**Spec:** [`FFN_OBSERVATORY.md`, R40](../architecture/FFN_OBSERVATORY.md#r40-noise-floor-tool)  
**Implementation:** `tools/ffn_observatory/research/noise_floor.py`  
**Acceptance:** `tests/test_s3_o40_noise_floor.py`

Separates within-seed repeat variance from between-seed variation and reports a paired row bootstrap interval. It reports diagnostics and does not decide whether a gain passes a gate. `[host]`

Acceptance uses deterministic synthetic replicates. Selection-facing records must be aligned to the fixed 133-row selection cohort; the acceptance fixture is 133 rows. This task does not launch seed runs or train models.

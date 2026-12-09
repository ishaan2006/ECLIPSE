# E045 pointer-style digit copy inside `<calc>`

Question: does a sequence-aware pointer head (instead of set-membership copy boosting) fix digit copying in the frozen Stage 3 student? Follows the recommendation in `experiments/E038_error_localization/summary.md`.

Setup: frozen `build/S3-T19b/student_best.pt`; only a ~33k-parameter head trains (`train/stage3_pointer_copy.py`). Training rows are the 2,524 non-selection training rows; evaluation is the fixed 133-row selection split only. The 150-row arithmetic eval and old eval are not loaded.

Reproduce: `.venv/bin/python train/run_e045_pointer_copy.py` (about 15 minutes on MPS), `.venv/bin/pytest -q tests/test_stage3_pointer_copy.py`.

Status: hypothesis not falsified on the selection split (single seed). Not merged, not evaluated on the 150-row eval.

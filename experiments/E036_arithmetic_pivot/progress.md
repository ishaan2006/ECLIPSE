# E036 progress
- 2026-11-12: hypothesis.md written before runs. Old checkpoints archived under build/archive/stage3_superseded_before_arithmetic_pivot/ (nothing deleted); originals restored to build/S3-T18 and build/S3-T19.
- Next: teacher fine-tune (1,500 iterations) -> build/S3-T18b; student distillation (1,500 iterations) -> build/S3-T19b; then evaluation and failure analysis.
- 2026-11-12T16:04:21Z launched run_e036_arithmetic_pivot.sh (see run.log, pid.txt)
- 2026-11-12 16:27Z run1 finished. Selection by old 45-token eval loss was a mistake: the student's saved "best" is iteration 0 (untrained warm start) because the general-eval loss never beat it. Teacher run1 saved step 100 for the same reason. Run1 outputs archived unchanged in build/archive/E036_run1_selected_by_old_eval/ and experiments/E036_arithmetic_pivot/run1_selected_by_old_eval/. Its arithmetic metrics are NOT valid results for the distilled student.
- Run1 teacher: arithmetic bot loss 8.38 -> 0.81 (step 100), expression exact match 0/150, repetition of </calc> in raw output.
- v2: selection now on a fixed 5% held-out split of TRAINING rows (expression accuracy, then loss), arithmetic eval still untouched.
- 2026-11-12 17:21Z v2 student finished. Teacher v2: calc answer accuracy 0.980, syntax 0.993. Student v2: syntax 0.987 (target 90%, met), answer accuracy 0.593 (target 80%, falsified). Phase 2 and Phase 3 not run. Results and conclusions written. Failure records in experiments/E036_arithmetic_pivot/student/arithmetic_eval_records.jsonl.

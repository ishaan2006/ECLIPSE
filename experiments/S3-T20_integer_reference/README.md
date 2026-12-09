# S3-T20 integer reference

Status: host conversion loss gates pass; generated answer accuracy remains limited.

Reproduce from the repository root:
```
.venv/bin/python -m tools.validate_stage3_integer_model --checkpoint build/S3-T17/winner_checkpoint.pt --output build/S3-T20/t17_quality_final.json
.venv/bin/python -m tools.validate_stage3_integer_model --checkpoint build/S3-T19b/student_best.pt --output build/S3-T20/t19b_quality_final.json
.venv/bin/python -m tools.build_stage3_golden --checkpoint build/S3-T17/winner_checkpoint.pt --output golden/stage3/t17
.venv/bin/python -m tools.build_stage3_golden --checkpoint build/S3-T19b/student_best.pt --output golden/stage3/t19b
```

The quality metric compares integer logits with the same frozen QAT checkpoint on 45 old held-out conversations (2,822 masked targets). The separate 150-row arithmetic evaluation is untouched. Runtime goldens are synthetic fixtures, never training data. This is L1 host evidence, not emulator/device verification.

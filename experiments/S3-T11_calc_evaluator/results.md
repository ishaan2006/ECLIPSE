# S3-T11 C evaluator

- Result label: `[CEmu-standin-rom]` (OS 5.3 stand-in ROM; no device result).
- CEdev 19.1.0 build: `calc/stage3_calc_test/bin/S3CALC.8xp`.
- The C parser uses recursive descent and checked `int32_t` intermediates; it contains no `long long` operations. Multiplication is range-checked with magnitude division before multiplication.
- Result block: `run_status=COMPLETE`, `calc_count=311`, `calc_mism=0` against `golden/stage3_calc/golden_vectors.jsonl`.
- Verification: L2 exact match in CEmu.

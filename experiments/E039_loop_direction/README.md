# E039 loop-direction edit

Question: can the loop direction from E038a be removed by projecting selected INT8 down-projection columns at their frozen power-of-two shifts?

Setup: the frozen `build/S3-T19b/student_best.pt`, the counterfactual `strip929` result injection mode, and the fixed 133-row `split_selection_rows_out_of_training` selection split. The sweep does not load the 150-row arithmetic eval or old eval unless a configuration passes the paired selection gate. No training is performed.

Reproduce the sweep with `.venv/bin/python train/run_e039_loop_direction.py`. Reproduce integer parity with `.venv/bin/pytest -q tests/test_stage3_e039_integer_edit.py`.

Status: rejected. All clamp-free configurations had `b=0`, `c=0`, and one-sided sign-test `p=1.0`; all width-32 configurations clamped and were rejected. No winner checkpoint was written.

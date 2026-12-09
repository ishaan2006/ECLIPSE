# E038 error localization

Question: on the fixed 133-row selection split, are the student’s errors caused by repeated calculation closings, a stable concentrated digit direction, a larger inference top-k, or missed digit copying?

Setup: frozen student `build/S3-T19b/student_best.pt` and teacher `build/S3-T18b/teacher_chat.pt`; `split_selection_rows_out_of_training` at fraction 0.05 and seed 20261112, with an assertion that the selection contains exactly 133 rows. E038 performed no training, made no weight changes, and did not load the 150-row arithmetic eval.

Reproduce with `.venv/bin/python train/run_e038_localization.py`. The complete `[host]` measurements are in `results.csv` and the gate table is in `results.md`.

Status: measurement complete. The counterfactual `strip929` loop gate passed and triggered the E039 loop-direction edit. E038c and E038d did not pass their edit gates.

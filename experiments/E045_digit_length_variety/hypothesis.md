# E045 hypothesis: more varied operand digit lengths in arithmetic `<calc>` training data [host]

Written and committed before any E045 data is generated or any model is trained.

Background: E038 showed two thirds of student errors are digit-copy errors inside `<calc>`, and the E036 training
generator draws almost every operand with 1 to 3 digits (`randint(0, 999)`). Hypothesis: the student's copy
readers are under-trained on other operand lengths, so adding programmatically generated rows with operand
lengths 1 to 6 digits (deterministic, seeded, results from `reference/stage3_calc_evaluator.py`) improves digit copying.

Design (one variable): two arms fine-tuned from the frozen `build/S3-T19b/student_best.pt` with the same steps,
seed, learning-rate schedule and batch size.
- Control: the existing 2,657-row active file minus the fixed 133-row selection split (unchanged data).
- Treatment: the same rows plus synthetic varied-digit-length rows. Raw and original data are not modified.
Evaluation: ONLY the fixed 133-row selection split (`split_selection_rows_out_of_training`), greedy decoding
without `<calc>` injection, metric `calc_answer_accuracy` counted in rows out of 133. The 150-row eval and the old
45-token eval are never opened.

Prediction (falsification numbers in brackets):
1. Treatment answer-correct rows exceed control answer-correct rows by at least +6 of 133.
   [falsified if treatment - control < +6]
2. The paired difference is not noise: exact two-sided sign test on discordant rows (b = treatment right and
   control wrong, c = the reverse) gives p < 0.10. [falsified if p >= 0.10]
3. No regression: treatment selection bot-token loss is at most 10% above control. [falsified if worse by more than 10%]

The result is a keep only if all three hold. Treatment - control < +6 means the idea is rejected, even if the
treatment beats the frozen starting checkpoint (the control arm separates "more fine-tuning" from "more varied data").

Labels: every number is `[host]`. Nothing here is a calculator claim.

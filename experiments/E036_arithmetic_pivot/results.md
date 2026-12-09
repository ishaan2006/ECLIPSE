# E036 results: arithmetic and unit-conversion pivot [host]

All numbers are `[host]` (MPS training, CPU/MPS evaluation). Nothing here is a calculator measurement.

## Runs
| Run | Teacher checkpoint selection | Student checkpoint selection | Status |
|---|---|---|---|
| run1 (archived) | general 45-token eval loss | general 45-token eval loss | invalid: selected untrained iteration 0 (student) and step 100 (teacher). Archived in `build/archive/E036_run1_selected_by_old_eval/` and `experiments/E036_arithmetic_pivot/run1_selected_by_old_eval/` |
| v2 (reported) | expression accuracy on a held-out 5% of TRAINING rows (loss tie-break) | same | final |

The arithmetic eval (150 rows) was never used for checkpoint selection. Selection rows are a fixed 5% split of the training file, seed 20261112, excluded from training.

## Teacher v2 (`build/S3-T18b/teacher_chat.pt`, 1,500 iterations, saved at iteration 1,100)
- Arithmetic eval: bot-token loss 8.38 -> 0.12; `<end>` rate 1.00; valid `<calc>` syntax 0.993; calc answer accuracy **0.980**.
- Per category (answer accuracy): arithmetic 0.978, calc errors 0.867, precedence 1.000, reverse conversion 1.000, unit conversion 1.000, word problem 1.000.
- General 45-token eval (regression): bot-token loss 5.30 -> 5.59 (baseline checkpoint was 1.24). Pivot cost on general chat.

## Student v2 (`build/S3-T19b/student_best.pt`, 1,500 iterations, saved at iteration 1,500)
- Arithmetic eval: bot-token loss 2.68 -> 0.21; `<end>` rate 1.00; valid `<calc>` syntax **0.987**; calc answer accuracy **0.593**.
- Per category (answer accuracy / valid syntax):
  - arithmetic 0.533 / 1.000 (45 rows)
  - calc errors 0.533 / 1.000 (15 rows)
  - precedence 0.067 / 0.867 (15 rows)
  - reverse conversion 0.280 / 1.000 (25 rows)
  - unit conversion 1.000 / 1.000 (40 rows)
  - word problem 0.900 / 1.000 (10 rows)
- Held-out training selection set at the saved checkpoint: expression accuracy 0.571, bot loss 0.304.
- General 45-token eval (regression): best bot-token loss 3.78 (baseline 1.59 at warm start; 1.38 in the earlier 261-row run). Story validation loss 4.16 (warm start 4.10).

## Targets from the brief
| Target | Result | Verdict |
|---|---|---|
| Student valid `<calc>` syntax >= 90% | 98.7% | met |
| Student calc answer accuracy >= 80% | 59.3% | **falsified** |
| Teacher answer accuracy (not a stated target) | 98.0% | reference |

## Phase decisions
- Phase 1: done (above).
- Phase 2 (exact-reward): not run. Its trigger was a low valid-calc rate, and valid-calc is 98.7%. The gap is answer accuracy, which that trigger doesn't cover.
- Phase 3 (weight-level edits): not run. You asked to finish this run and commit.

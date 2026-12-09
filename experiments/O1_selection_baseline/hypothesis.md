# O1 selection baseline (measurement only)

Label: [host]. Source plan: claude/STAGE3_UNIFIED_PLAN.md section 5b, build order item O1 (R01 baseline records).
This is a measurement. It changes no weights, runs no training, and reads no evaluation rows.

## Planned change
None. The checkpoint is read, scored, and not modified. No candidate is created.

## Prediction
On the 133 selection rows, the student checkpoint build/S3-T19b/student_best.pt returns 76 correct rows on the
no-injection path (raw_no_injection), the path E038 used to report 76/133 at k=32. The shipped runtime-injection path
(shipped_runtime_injection) is measured separately and is predicted to give the same count, because the first <calc>
expression is determined by the identical greedy prefix before any injection.

## Kill criterion
If the raw_no_injection count is not 76, the records are not used for anything. The run stops and reports the count.
Numeric gate: observed correct rows must equal 76.

## Baseline
The same student checkpoint, the same 133 selection rows (split_selection_rows_out_of_training, fraction 0.05,
seed 20261112, from datasets/stage3_chat/train/chat_train_45tok.jsonl), and the same top-k of 32 from the config.

## Split and decode mode
Split: 133 selection rows only. No eval rows (the 150-row arithmetic eval is not loaded). No probe rows.
Decode modes: raw_no_injection (E038 path, the source of 76/133) and shipped_runtime_injection (runtime path with
<calc> result injection). The label "shipped" refers to the second path only. The 76 figure is not a shipped-mode
result by the plan's own definition.
Device: mps. Counts are exact only within one device.

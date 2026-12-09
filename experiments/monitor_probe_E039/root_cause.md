# E039a probe baseline root cause

All measurements and counts below are `[host]`; no `[device]` result is claimed.

## Ordered checks

1. **Split and scorer behavior.** The frozen F51 split contains 200 prompts (34 each at digit lengths 1–5 and 30 at length 6). The monitor run saved 200 per-row results and reports 9/200 correct (4.5%). Its scorer uses `answer_correct_from_reply_ids` on the generated reply and the gold runtime result; it does not evaluate the model's expression to decide numerical correctness. It separately uses `classify_first_calc_expression` for failure classes. I directly re-evaluated each frozen probe's gold expression with `evaluate_expression_or_error`: 200/200 matched the stored gold answer. Thus split reference/scorer inconsistency does not explain the low score. The class mix is 88 A, 97 B, 3 D, 2 other, and 1 syntax/no-calc among 199 failures; 9 are correct. Digit-length accuracy is 2/34, 2/34, 5/34, 0/34, 0/34, and 0/30 for lengths 1–6 respectively.

2. **Decode mode and token cap.** The baseline monitor calls `generate_bot_reply_with_calc_runtime`, the shipped runtime-injection path, whose default `max_new_tokens` is 45. The selection baseline uses the same function with the same default and labels its records `shipped_runtime_injection`. The E039 constrained probe monitor also caps generation at 45. The measured baseline therefore is in the same decode mode and token budget as selection; decode-mode or truncation mismatch is not the cause. The persisted run metadata confirms the baseline mode as `baseline_shipped`.

3. **Hygiene scorer bug.** The evaluator bug is real: trailing whitespace may be rejected, and Python `str.isdigit()` accepts non-ASCII numerals. Neither behavior changes the probe's answer correctness path described in check 1. A direct character scan found no boundary-whitespace or non-ASCII expressions in saved O1 shipped records (131 expressions), O1 raw records (131), specified E039 records (131), E039 run 1 records in the shared observatory worktree (130), or the 311 golden vectors. All 200 frozen probe reference expressions are ASCII and whitespace-free. Re-scoring the probe gold expressions produced 200/200 stored answers. Thus the known bug does not explain 9/200 and no saved result is affected by those bug classes.

## Conclusion

The 4.5% figure stands as the existing `[host]` shipped-mode baseline measurement: the first two suspected pipeline faults do not fit the evidence, and the scorer bug does not affect the correctness metric or any saved expression in the audited records. Probe difficulty is materially different from selection: 34/34 probes use each digit length 1–5 and 30 use length 6, while the selection baseline is 76/133 (57.1%) over its own split. The result is best described as a hard, length-balanced probe split dominated by literal-copy and structure failures, not as evidence of a broken evaluator.

**Rerun limitation:** this worktree does not contain `build/S3-T19b/student_best.pt` or `.venv/bin/python`; the shared build directory only has a `DONE` marker. No fresh forward pass was possible here. The report relies on the saved monitor forward-pass records and verified scorer/reference re-score above. No new result was written over the preserved monitor output.

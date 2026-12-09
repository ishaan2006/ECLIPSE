# X30: digit confusion and accuracy by position and length

Question: where in a number do the shipped model's arithmetic results go wrong? [host]

Command (repo root, no model run): `python experiments/X30_digit_confusion_by_position/analysis.py` writes `summary.json` and `results.csv`.

Sources: main = `experiments/O1_selection_baseline/records_shipped_runtime_injection.jsonl`; second = `records_raw_no_injection.jsonl`. 133 selection rows. Both give identical numbers here (both 76/133 correct).

Definitions: expected digits = `gold_result`, produced = `evaluated_result`, minus signs dropped, aligned from the right (position 0 = units; "from left" tables index the same digits from the gold's left end). A produced result shorter than the gold gives produced digit "none". Rows with a null or non-integer result (9 of 133) are not scored. Row correctness is the recorded `verdict.numerical_correct`, not re-judged. The expression-operand confusion was not computed (the records hold the produced expression but aligning it to the gold expression is ambiguous); only result digits are covered.

Status: complete.

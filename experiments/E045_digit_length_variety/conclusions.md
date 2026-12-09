# E045 conclusions [host]

Status: blocked before fine-tuning. The hypothesis is untested, neither accepted nor falsified.

Generated 1,810 deterministic synthetic rows with seed 20261113: 1,096 arithmetic, 374 precedence,
and 340 unit-conversion rows. Operands span one to six digits. Every answer uses the repo's integer
`<calc>` evaluator. Two identical generation runs produced SHA-256
`e0e7c4e281e4718464d70055737fe48070af792568d3ef1114635c82589cbc74`.
The manifest records filtering counts and the original active-file hash. No API calls were made.

The fixed split loads as 2,524 control rows and 133 selection rows; treatment has 4,334 rows.
No model evaluation ran. The 150-row eval and old eval were not opened.

PyTorch reports MPS built but unavailable. Direct tensor allocation fails with:
`MPS backend is unavailable: no supported Metal GPU was found.` The runner also fails before training,
rather than silently switching to CPU. This session cannot grant itself GPU access.
`results.csv` contains preflight measurements only; there are no measured accuracy, loss, or timing results.

Remaining: run both 600-step arms from `build/S3-T19b/student_best.pt` in an MPS-enabled session,
within the runner's 7,200-second total wall-clock limit. Score only the 133-row selection split.
Keep only if treatment gains at least six correct rows, paired exact sign-test p < 0.10,
and treatment bot-token loss is at most 1.10 times control loss. These are the original committed criteria.

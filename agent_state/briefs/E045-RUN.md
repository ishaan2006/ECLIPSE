# E045-RUN (plan section 4 E045; section 6 rules 1 and 2)
Goal: copy-scalar sweep, inference only, no training: scalar in {0.5, 1.0, 1.5 (no-op, required), 2.0, 3.0} on the 133 rows in shipped mode, using F67 budget ladder runner. Keep only if a non-no-op beats the 1.5 no-op by the keep rule. Report whether the best scalar changes with digit length.
Hypothesis first (E045 draft from s3-agy-drafts-e044-e047 — remove DRAFT). Acceptance: experiments/E045_copy_scalar_sweep/ results and verdict; make -C tests fast passes. needs_gpu=0.

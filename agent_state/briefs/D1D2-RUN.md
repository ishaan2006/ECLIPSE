# D1D2-RUN (plan section 4 D1, D2; section 5b diagnostics; section 7)
Goal: run D1 (linear probes per layer for copied prompt number and digit index, with shuffled-label control) and D2 (attention on single-digit probe pairs via F65/O14; weight-only copy-head ranking via F66) on the INCUMBENT model (E039 constrained shipped mode, checkpoint build/S3-T19b/student_best.pt).
Tools already on the branch: tools/ffn_observatory/research (F65, F66, O14, D1 probe script from s3-d2-copy-head-tools). Check first.
Predictions (plan section 7): copy index weakly readable before layer 3; no strong copy head. Kill: a strong copy head found means E046 is dropped.
Write: experiments/D2_copy_head/ results (results.csv, summary.md), hypothesis already committed by s3-d2-copy-head-tools (check its DRAFT marker; remove it before run and commit first). Labels [host].
Acceptance: tests for the probes pass; the shuffled control gives chance accuracy; make -C tests fast passes.
Successor: as in COMMON.md step 3.

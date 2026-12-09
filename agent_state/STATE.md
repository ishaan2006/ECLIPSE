# STATE

2026-12-04 S3-T24 shared result layout: direct and generated tools use pixel-measured rows. Both upload variants are current. [host] 2,621 fast tests passed. [CEmu-standin-rom] The two builds produced identical result screens for the reported integral. See build/S3-T24/math-layout/.

2026-12-04 S3-T24: ECLCHAT phrase fast path and bounded span retry completed on s3-eclchat-stackfix-speedup. Current device upload is build/ECLCHAT_UPLOAD/ (19 transfer files, 16/42 sectors) with incumbent 160-width model weights. Device validation remains H014.

2026-11-18 S3-TH-REFUSAL [host-int]: complete factual/OOS refusals added; 37 focused tests pass. Locked fact metric cannot reward refusals. Latest checkout exact 99.80%, feasible 96.72%, zero false refusals, including concurrent math changes. Sources kept uncommitted to preserve concurrent edits. See experiments/S3_think_harder_openevolve/refusal_checks/README.md.

2026-11-17 [CEmu-ti84ce-os5.8.2] K1 mixed-width matmuls took 9,777 median ticks for the rebuilt control and 9,736, 9,706 and 9,689 for iterations 8–10. All 1,600 outputs matched each pass. Iteration 9 adds 1,600 bytes of static RAM. Evidence in `experiments/S3_k1_dense_kernel/followup_results.csv`.

2026-11-17 S3-MINGRU [CEmu-ti84ce-os5.8.2] completed eight optimization iterations. The 655,360-MAC projection pass takes 17,564 median ticks, down from 18,047. All builds matched the 2,560-output integer oracle. Evidence in `experiments/S3_mingru_bench/results.csv`.

2026-11-17 S3-K1 dense kernel follow-up [CEmu-ti84ce-os5.8.2] completed at 9,778 median ticks with 0/1,600 mismatches. The current worktree fast suite stops at 26 pre-existing Ruff errors in the Stage 3 tool-use work. See `experiments/S3_k1_dense_kernel/followup_results.csv`.

2026-11-14 documentation update: see `PROJECT_DISCOVERIES.md` for current evidence synthesis and X-series reporting audit. X45 correlation is hard-coded; X40/X42 do not measure claimed quantities. Documentation only; no model/runtime changes. Main fast suite: 2023 passed [host].

Updated: 2026-11-12, after merging every worktree branch into `main` (single integration commit series).
Branch: `main`. Verification: `make -C tests fast` on the merged tree passed (869 passed, 26 deselected, 1 xfailed; Ruff clean).

## Where the project is

Stage 3 (chat model on the calculator) is in deployment work. Labels: `[host]`, `[host-int]`, `[CEmu-standin-rom]`, `[device]`.
There are **no `[device]` results** and no emulator run of the Stage 3 model yet.

- Model: `train/configs/stage3_final.json` (6 layers, width 256, 4 routed experts, top-32 mask, class-factored head, copy
  operator, 4,405,760 parameters). Checkpoints are gitignored under `build/`.
- Integer reference: S3-T20 corrected (residual range, top-32 before saturation, attention max subtraction). Loss gate
  passes on both checkpoints (T17 +0.54%, T19b -0.37% against QAT) `[host-int]`.
- Archive size: the INT8 export (4.41 MB) does not fit 42 sectors. S3-T21 grouped INT4 (group 32) gives a 2.47 MB
  payload that passes the loss check `[host-int]`. Packer: `compiler/pack_stage3_model.py`.
- Decode mode (E048, `experiments/E048_deployed_decode_mode`): operand constraint inside `<calc>`
  (`reference/stage3_calc_constraint.py`, mode `numbers`) plus result injection with its leading token 929. Correct
  selection expressions go 77 to 107 of 133 `[host-int]`, 0 repeated `</calc>` replies. These are the runtime defaults
  in `reference/stage3_chat_runtime.py`. The 150-row arithmetic eval has NOT been read in this mode.
- Goldens: `golden/stage3/t17`, `golden/stage3/t19b` regenerated in the shipped mode; `golden/stage3/deployment` from S3-T21.

## Known problems

- Answer quality is the main limit, not conversion: about 26 of 133 selection rows still wrong in the shipped mode
  (wrong operator or direction, and legal-but-wrong operands). Constraint cannot fix these.
- Packed INT4 weights change individual answers (21 of 133 rows differ from INT8, net +1). Loss check alone does not show this.
- Stage 3 C runtime (`calc/infer_stage3_chat`) must implement the shipped decode mode (see `docs/stage3_integer_arithmetic.md`)
  before its goldens can match.
- Physical calculator unavailable; H014 remains queued. Nothing is claimed on the device.

## Branches

All worktree branches are merged into `main`. Merge conflicts in `agent_state/` bookkeeping were resolved by keeping
both sides (append-only logs and union of text), with `TASKS.json` unioned by task ID (higher status kept).
Some older logs therefore contain stale status lines; this file is the current summary.

Left out of `main` on purpose:
- `task/P4-T11.4.3-mixed-forward-cemu` (one WIP commit, 6686ab3). Superseded by the corrected E027 mix on `main`; its
  code would reintroduce the retired 3 MiB budget. The branch is kept in the repo.
- The `E040b` earlier blocked attempt was kept as `experiments/E040b_earlier_blocked_attempt`, not dropped.

## Next steps

1. Read the 150-row arithmetic eval once, in the shipped mode, on the integer and packed models (record in O47-style ledger).
2. Port the shipped decode mode and packed weights to `calc/infer_stage3_chat`; match the regenerated goldens token for token.
3. Emulator check, then the device bundle (S3-T25) and H014 handoff.

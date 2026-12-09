# FFN Observatory decisions

Each entry: date, decision, alternatives rejected, reason, requirement IDs. Decided by the implementing agent unless
marked as owner.

## D001 Work in an isolated worktree on task/FFN-observatory (2026-11-12)
- Alternative rejected: editing the main TIG1 checkout, which is on `task/E039-constrained-calc-decoding` with
  unrelated untracked files and an active branch.
- Reason: isolates work, avoids switching another checkout, and keeps `.worktrees/` (already gitignored) as the location.
- IDs: all.

## D002 Shared ledgers are written only by the coordinating agent (2026-11-12)
- The prompt allows parallel agents, but no sub-agent was started in this session. All lanes were executed by one agent
  in dependency order. Recorded in SWARM_TASKS.json.
- IDs: all.

## D003 Measurement contract: final hidden values entering the down projection (2026-11-12)
- Counts use the value that enters `down` (after mask and quantization), not the pre-mask activation.
- Reason: matches the spec definition "actual hidden value passed into the down projection".
- IDs: F03, F04.

## D004 Eligibility: observation mask AND routing, computed by the session (2026-11-12)
- Routed banks: `valid & observed & routed==expert`. Anchor/dense banks: `valid & observed`.
- The model passes raw routing indices; the session owns eligibility so the model cannot misreport denominators.
- IDs: F02.

## D005 Unrouted experts are skipped only when they have zero eligible rows (2026-11-12)
- The session raises MissingObservationError if a routed bank with eligible rows was not emitted. Zero-eligibility
  experts are recorded as skipped in the batch record.
- IDs: F02.

## D006 Null, not zero, for stage counters that were not captured (2026-11-12)
- Quantization counters (`quantization_zero_count`, `saturation_count`, `boundary_count`) are absent unless a
  QuantizationSpec is declared. `selected_count` is absent when no top-k mask was applied. Export writes these as
  empty cells.
- IDs: F03, F04.

## D007 Saturation uses the pre-clamp code, boundary uses the final code (2026-11-12)
- Saturation: pre-clamp code outside [code_min, code_max]. Boundary: final code equal to a bound.
- Reason: the spec separates clipping from landing on a bound.
- IDs: F03.

## D008 Stage 3 model edit: optional observer attributes and stage capture, no math change (2026-11-12)
- `SequenceRoutedExpertMLP` gained `observer`, `observer_layer_index`, `attach_observer`, `detach_observer`.
  `_apply_relu2_and_topk` takes an optional `top_k` and `stages` dict; the anchor path now uses the same helper.
- Reason: avoids a second implementation of ReLU², top-k and quantization (DRY rule); the disabled path executes the
  same tensor operations as before.
- Verified by the parity test (outputs, dtype, shape, RNG) on CPU and MPS, and the full fast suite (336 passing).
- IDs: F04.

## D009 Stage 3 top-k: selection is taken from actual topk indices (2026-11-12)
- `torch.topk` indices produce the mask. No reconstruction from values. When top-k does not apply, selection is
  absent (null), not "all selected".
- IDs: F03, F04.

## D010 Storage: one SQLite file per run; batch commit in BEGIN IMMEDIATE (2026-11-12)
- Single writer, read-only readers (`mode=ro`). Payload checksum deduplicates reruns and detects conflicts.
- Alternative rejected: per-bank files, because they cannot share a transaction.
- IDs: F06.

## D011 Integer counters are checked int64; float moments use Chan's merge (2026-11-12)
- Overflow raises OverflowError. Empty sides contribute nothing, so null moments stay null.
- IDs: F03.

## D012 Config loader accepts flat configs or wrapper documents with a nested `config` (2026-11-12)
- Reason: `train/configs/stage3_final.json` is a wrapper with metrics. Architecture keys are validated strictly; wrapper
  metadata goes into provenance (`config_variant`). Unknown architecture keys are refused.
- IDs: F07.

## D013 Input validation: reject, never truncate (2026-11-12)
- Over-length sequences, duplicate sample IDs, out-of-range token IDs, empty files and non-integer tokens all fail.
- Reason: spec section 10 ("Enforce model max length; do not silently truncate").
- IDs: F07.

## D014 Result label and reporting (2026-11-12)
- Every manifest and CLI line carries `[host]`. Quantized PyTorch execution is host float with fake quantization, not
  integer execution.
- IDs: F07, F12.

## D015 Commit attribution (2026-11-12)
- The repository's AGENTS.md forbids attribution lines in commits. Commits therefore carry no Co-Authored-By trailer,
  following the project's instruction rather than the generic attribution note.

## D016 Dependencies of R features are parsed from the spec text (2026-11-12)
- `dependencies` in FEATURES.json are every `R##` reference in the entry text. Some are gate or reporting references
  (for example R25 mentions R46). Treat them as a superset of hard prerequisites; the spec text is the authority.
- IDs: all R.

## D017 Demo and performance numbers are labelled and not claimed as model results (2026-11-12)
- The demo checkpoint is a random initialization of the real architecture. Counts describe that model only.
- IDs: F11, F12.

## D018 Ignored local assets are linked into the worktree (2026-11-12)
- `third_party/`, `datasets/`, `eclipse_private/`, `CEdev/`, `build/` were symlinked from the main checkout so the
  existing fast suite can run. These paths are gitignored; no content was copied or committed.
- IDs: F11 (environment).

## D019 Trained-checkpoint input uses training-corpus rows, not evaluation splits (2026-11-12)
- Rows come from `datasets/stage3_chat/train/chat_train.jsonl`. The 150-row arithmetic evaluation and the
  development eval files were not read for observation.
- Reason: spec section 7 forbids consuming protected evaluation to test integration, and the research plan names the
  eval splits as protected or selection-only.

## D020 Overlong conversations are skipped by the preparation script, not truncated by the collector (2026-11-12)
- 36 of 211 rows exceed the 128-token window and are skipped and counted in the summary. The collector refuses
  over-length input outright.
- Alternative available with the flag: `--overlong cut-to-training-window`, which mirrors training's own cut and is
  recorded in the summary. Not used for validation.

## D021 Token-ID provenance is mandatory (2026-11-12)
- Spec section 10 requires a tokenizer hash for tokenizer IDs, or an explicit external-vocabulary declaration.
  `collect` requires `--input-provenance`. The preparation summary satisfies it.

## D022 Writer lock and reconciliation to `interrupted` (2026-11-12)
- A `writer.lock` file records the writer's pid. A run whose status is running and whose pid is dead reconciles to
  `interrupted` on inspect, verify, or restart. No completion is inferred from output files.

## D023 Restart is a new run linked by `parent_run` (2026-11-12)
- Spec section 5 MVP rule. Only aborted, failed, or interrupted parents are accepted; the parent is never modified.

## D024 Training-wrapper checkpoints are accepted; embedded architecture must match (2026-11-12)
- `build/S3-T19b/student_best.pt` stores weights under `model_state_dict`. Loading it strictly into the explicit config
  is allowed. An embedded architecture that differs from the explicit config is refused.

## D025 Cross-device differences are reported as measurements, not failures (2026-11-12)
- The validation script's `cross_device_comparison` is informative. Equality across devices is not claimed.

## D026 Overhead is reported as measured; optimization deferred (2026-11-12)
- The 20% target is a goal, not a gate (spec section 7). The measured 46.7% (CPU) and 92.5% (MPS) are recorded.
  An on-device reducer would need equivalence tests and is listed as optional follow-up.

## D027 Neutrality is defined as bit-identical outputs plus unchanged torch RNG state (2026-11-12)
- Checked per batch by the validation script on real weights, not only in unit tests.

## D028 Swarm leader takes over the FFN Observatory integration branch (2026-11-12)
- Run `run_c43842bbdc94` (Orca) coordinates completion of all 145 IDs on `integrate/ffn-observatory`. The leader does
  not write feature code; workers do. Decided by: swarm-leader, per the swarm leader prompt section 5.
- The prompt path in the owner's launch command (`porcupinefish/docs/...`) does not exist. The file was found at
  `/Users/ishaandixit/TIG1/docs/architecture/FFN_OBSERVATORY_SWARM_LEADER_PROMPT.md` and copied into this worktree
  (commit 7a44243). Affected: process only.

## D029 Worktree environment links (gitignored, not committed) (2026-11-12)
- New worktrees lack gitignored shared assets. The leader links them in this worktree, and each worker must do the same:
  `.venv -> /Users/ishaandixit/TIG1/.venv`, `third_party -> /Users/ishaandixit/TIG1/third_party` (llama2.c `model.py`),
  `CEdev -> /Users/ishaandixit/TIG1/CEdev` (convbin), `build/P5-T01.1 -> /Users/ishaandixit/TIG1/build/P5-T01.1`
  (only the subdirectory, so tests never write into the shared `build/`).
- Reason: without these, 4 baseline tests fail at collection or on missing inputs in a fresh worktree.

## D030 Resume wave 1 reconciliation workers with OpenAI Codex (2026-11-12)
- Claude workers A1-A6 stopped with "Claude hit its session limit".
- Per AGENTS.md ("A preferred model is not available on the Codex plan | Use the strongest available model, log it")
  and Orca orchestration recovery protocols, all six failed Claude worker dispatches were fenced, stopped, and released.
- Tasks task_16eaed6f682a through task_6023020d5ec7 were updated to ready and relaunched with `--agent codex` (gpt-6-luna)
  in their existing worktree placements ffn-audit-A1 through ffn-audit-A6.
- Decided by: swarm-leader.
- IDs: F01-F12, I01-I08, R01-R125.

## D031 Finish swarm: integration branch, shared-file rule (2026-11-13)
- The finish leader was launched in worktree `Finish-Project` (branch `Finish-Project`, at `main`). It was
  fast-forwarded to `integrate/ffn-observatory` (71b4288; 0 commits ahead, so no history change). Per the finish
  prompt's closing note, `Finish-Project` is the integration branch; workers use `--base-branch Finish-Project`.
  Rejected: resuming in `ffn-swarm-leader` (another agent's worktree; not to be touched).
- Shared registration files (`__main__.py`, `server/**`, `viewer/**`, `research/__init__.py`, test/ruff config) are
  edited only by the task whose MAY EDIT list names them (F11B: server/viewer/pytest markers; F12: `__main__.py`).
  Research features ship as their own modules with `python -m tools.ffn_observatory.research.<module>` CLIs.
  Rejected: a plug-in registry first (adds a serial bottleneck; existing research modules already follow the
  per-module CLI pattern). Decided by: swarm-leader. IDs: all remaining.

## D032 Research views ship as service + CLI/JSON first; viewer registration is a later task (2026-11-13)
- "View/dashboard" features (R60, R85, R103, R120, ...) deliver tested services with JSON/text output. A single later
  task registers research reports into the read-only API and viewer after F11B merges (spec 15: thin tested services
  before polished dashboards). Decided by: swarm-leader.

## D033 Finish swarm reuses run run_c43842bbdc94; stale dispatches released (2026-11-13)
- `run-use run_c43842bbdc94`. Failed dispatch ctx_aac9d2bf1b9d (R47/R52) inspected: its last commit 950a1b1 is already
  in the integration branch and the ledger shows R47/R52 verified at 47edbaa; released. ctx_01af1e680e30 released.
- CEmu headless and the stand-in ROM exist locally, so R111-R114 are buildable for real as [CEmu-standin-rom]; they
  are NOT legal blocks. Task DAG: 5 truth-pass + 48 build tasks, specs in agent_state/ffn_observatory/finish_specs/.
  Decided by: swarm-leader.

## D034 Truth-pass downgrades applied; body gaps tracked as repair tasks (2026-11-13)
- TP3: R35, R41, R65, R101, R105 verified -> in_progress; R42 not_started -> in_progress. Leader spot-verified R105
  (`compute_used: float = 0.0`, a2_budget.py:17) and R41 (`parity` = not mismatches over final outputs only).
- TP2: I05, R52, R71, R78, R96 verified -> in_progress. Gate-met IDs with spec-body gaps (R02, R57, R63, F01, R40, R53)
  stay verified with the gap recorded in `limitations`; repair tasks close them before final audit.
- Flag for the cross-cutting audit: `tests/test_s3_observatory_training_diagnostics.py::test_before_e040_selection_fixture`
  reads `experiments/O1_selection_baseline/records_shipped_runtime_injection.jsonl` (selection-role records, not the
  protected final eval or frozen probe). Decided by: swarm-leader.

## D035 Truth pass complete: 27 verified IDs downgraded; 12 repair tasks (2026-11-13)
- TP1: F09, I03, R14, R80, R118. TP4: F05, I01, R32, R104, R87, R86, R125. (TP2/TP3 in D034.) Ledger now 53 verified,
  43 in_progress, 49 not_started. Leader reproduced the R32 bug: `check_loss_mask([7,5,929,6,2],[0]*5,[(1,4)]) == []`.
- Repair tasks FFX-INTPAR, F05ADAPT, FIXGOV, FIXTRAIN, FIXDIAG, FIXDIAG2, FIXCOPY, FIXMISC, BODY, STATS2, VIEWA, PROTECT.
  R87's remaining clause (trial selection reads count toward R56) is folded into FFX-REUSE at dispatch time.
- FFX-INTGAP (R42 runner) is dispatched only after FFX-INTPAR merges (manual dependency; Orca deps were fixed at creation).
- Ordering exception: FFX-MICORE (R10 ★, shared capture layer) dispatched ahead of some in-progress closures because six
  Tasks depend on it. Workers run as claude (default model, observed claude-haiku-5-5 in worker-list); leader reviews
  each merge with extra care. Decided by: swarm-leader.

## D036 Legacy-config allowlist for the trained checkpoint (2026-11-13)
- F12 found `collect` refusing build/S3-T19b/student_best.pt: its embedded config lacks `copy_operator_scalar`
  (added with default 1.5 in fa57aac, 2026-11-12 16:38, replacing a hard-coded `gate * 1.5 * context_presence`). The
  checkpoint file is from 2026-11-12 10:20, so 1.5 is the trained behaviour.
- Approved fix (F12 worker, runner.py): an explicit allowlist of post-hoc fields with their legacy values
  ({copy_operator_scalar: 1.5}); missing allowlisted field accepted only when the explicit config equals the legacy value,
  recorded in provenance; any other missing or differing field stays refused (D024 unchanged otherwise).
  Rejected: generic dataclass-default filling (could hide real architecture mismatches). Decided by: swarm-leader. IDs: F12, F07.

## D037 Approval of 7 paraphrase templates (2026-11-13)
- Swarm leader approved all 7 templates in `DRAFT_TEMPLATE_CATALOG` at version 1 (3 add, 2 subtract, 1 multiply, 1 divide).
  Review verified operand preservation, arithmetic operator matching, and exact gold results. Approval record committed
  as `docs/ffn_observatory/specs/R07_template_approval.json` with SHA-256 hash pinning for each template definition.
  Any post-approval definition mutation invalidates the hash and refuses sweeps. Reviewed fixtures committed in test suite.
  Decided by: swarm-leader (delegated authority). IDs: R05, R07.

## D038 Swarm worker agent transition to Codex (2026-11-13)
- Following account session limits on Claude workers, per user instruction and runbook policy, all subsequent
  worker dispatches switch from `--agent claude` to `--agent codex` using the configured token-efficient model
  (`gpt-6.1-sol`, reasoning effort low). Decided by: swarm-leader.

## D039 Wave 2 dispatches verified and merged (2026-11-13)
- Merged and verified: FFX-F11B (F11 browser tests + type-check), FFX-F11M (F11 resource measurements),
  FFX-F12 (offline quickstart & schemas), FFX-STATS (R116/R117/R120 bootstrap CIs, power, effect size),
  FFX-PAIRS (R05 minimal pairs & R07 paraphrase sweep), FFX-LOSSPREV (R37 error-gated loss preview),
  FFX-FIXTRAIN (R32 loss-mask 929-fix & R33 tokenization parity), FFX-MICORE (R10 direct logit attribution capture),
  FFX-PROBES (R18 linear probes), FFX-INTPAR (R41 stage integer parity & R42 accuracy gap),
  FFX-FIXGOV (R86/R101/R104/R105 governance repairs), FFX-KCYC (R44 kernel cycles).
- Baseline `make -C tests fast` on Finish-Project green (1317 passed, 14 skipped, 40 deselected, 1 xfailed; ruff clean).
  Ledger now: 75 verified, 25 in_progress, 45 not_started. Decided by: swarm-leader.

## D040 Exclusive transition to Antigravity CLI agent (2026-11-13)
- Per explicit user request ("after these models are done make sure all agents only use agy and the models on ag"),
  all subsequent swarm workers are dispatched with `--agent antigravity` using Antigravity's models.
  First AGY dispatches: FFX-REUSE (`ctx_f2abfb9af189`) and FFX-FIXMISC (`ctx_28cca59c0342`).
  Decided by: user instruction, executed by swarm-leader.



## D041 Final swarm completion and 145/145 features verification (2026-11-13)
- All remaining tasks in the DAG were dispatched exclusively with `--agent antigravity` per D040 (FFX-REUSE, FFX-FIXMISC, FFX-NOTEBOOK, FFX-GRADCONF, FFX-BODY, FFX-STATS2, FFX-VIEWA, FFX-PROTECT, FFX-CEMU, FFX-KVM, FFX-REPLAY, FFX-LATENCY, FFX-FLASHDIFF).
- Every branch was verified under targeted pytest, whole-repo Ruff, and full test fast suites, and merged `--no-ff` into `Finish-Project`.
- All 145 features in `FEATURES.json` are now verified (145 verified, 0 in_progress, 0 not_started, 0 blocked).
- State-coverage catalog updated to 47 transitions with zero gaps in `STATE_COVERAGE.md`.
- Full fast test suite: 1765 passed, 14 skipped, 46 deselected, 0 failed in 48.18s `[host]`; whole-repo Ruff clean; viewer-check clean.
- Decided by: swarm-leader. IDs: all 145 F/I/R requirements.

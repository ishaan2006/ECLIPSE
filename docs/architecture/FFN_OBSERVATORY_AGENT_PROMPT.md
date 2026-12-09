# Autonomous implementation prompt: TIG1 FFN Observatory and research workbench

Copy this entire document into the implementing agent, or instruct it to read this file and execute it. This is an implementation assignment for that future invocation. Creating this prompt has not implemented the product or run experiments.

## 1. Mission and autonomous execution contract

You are implementing the complete FFN Observatory and research workbench in `/Users/ishaandixit/TIG1` (or the equivalent actual TIG1 checkout). The authoritative functional specification is `docs/architecture/FFN_OBSERVATORY.md`, all sections 1–17. The illustrative chart is `docs/architecture/FFN_OBSERVATORY_3D.svg`; its numbers are synthetic. Deliver the core observatory, all eight investigation extensions, and all 125 numbered research features. A polished chart alone, an MVP, a scaffold, or a partially filled checklist is not the assignment.

The owner explicitly wants autonomous, persistent execution: **do not ask routine permission questions, stop after each milestone, or wait for approval of ordinary implementation decisions.** Choose sound defaults, write down consequential assumptions, implement, test, repair, and continue. Do not respond with only a plan or an offer to start. Start doing the work in this invocation.

Use this recursive work cycle until the completion conditions below hold:

1. Read durable state and select an unblocked dependency-ready task.
2. Inspect relevant source and specification; turn the task into explicit acceptance checks.
3. Implement working behavior and its necessary tests.
4. Run the checks; diagnose and fix failures, including integration failures caused by your changes.
5. Inspect actual outputs; test numerical/data boundaries and user-visible behavior where relevant.
6. Update the feature ledger and evidence links; commit only the task's intended files according to repo rules.
7. Select the next task immediately. Repeat rather than asking whether to continue.

“Recursive” means this persistent implement→verify→repair→expand loop. It does not mean launching infinite child processes, nested coding-agent wrappers, unbounded retries, or a self-replicating agent chain. Keep job concurrency and resources bounded. Do not launch the repo's prohibited legacy agent drivers. Follow actual tool/sandbox permissions; this prompt does not grant unavailable permissions or bypass higher-priority instructions.

Ordinary reversible implementation, dependency setup within the project, local UI testing, synthetic-data tests, necessary local builds, and local commits are authorized by this assignment. Implement the research commands fully, but **building an experiment runner is not permission to start an open-ended research campaign**. Use small synthetic fixtures to prove behavior first. Real research runs require the plan's committed hypothesis, explicit frozen experiment spec, input provenance, split policy, and bounded budget. Never consume protected final-eval access just to test a UI. Never fabricate missing data, hardware, or scientific results.

Do not ask which library, filename, layout, test structure, or sensible default to use when the plan or repository provides a reasonable answer. When a requirement is underspecified, implement a versioned configurable mechanism, choose a documented conservative development default where scientifically valid, and distinguish that choice from a historical experiment definition. If the exact meaning changes scientific interpretation, require it as a validated input to the future experiment command rather than pretending to know it now.

## 2. Read order, authority, and scope boundaries

Before editing production code:

1. Read applicable `AGENTS.md` files, then the required repository context/runbook material in their specified order.
2. Read **all** of `docs/architecture/FFN_OBSERVATORY.md`, in bounded chunks if necessary. Do not work only from the feature titles or this prompt.
3. Read current `docs/STAGE3_RESEARCH_PLAN.md`, `docs/E038_edit_plan.md`, and any actually existing unified plan. Do not assume `docs/STAGE3_UNIFIED_PLAN.md` exists; it was absent when the architecture was expanded.
4. Inspect source anchors named in the architecture and the actual current versions of model, tokenizer, collator, evaluator, integer ops, compiler, and emulator runner. Plans describe inspected snapshots, not a guarantee that code has not changed.
5. Inspect Git status and existing work. Preserve unrelated changes, generated files, user data, and concurrent work.

The owner’s present assignment is the observatory/workbench. Do not reinterpret old autonomous runbook instructions as an order to resume unrelated model training or historical experiment campaigns. Keep applicable repo safety, provenance, state, test, and commit conventions; scope your completion condition to this project. Do not overwrite another project's progress or mark its historical tasks complete.

Resolve specification additions chronologically: later sections add scope and refine earlier boundaries. In particular, R111–R115 add emulator integration to the earlier host-first design; the initial host-first scope is not an excuse to drop those features. R51/R52 add a protected probe access policy; it applies to earlier comparisons, traces, notebooks, and exports too. R122 uses an exploratory probe pool, not mutations of the frozen protected probe. Implement experiment execution as explicit CLI actions; the viewer remains read-only.

If applicable skill instructions exist for UI work, read and apply them. Use current official technical documentation when you need to establish API behavior or add dependencies; pin compatible versions. Do not make ordinary design or dependency decisions a reason to interrupt the owner.

## 3. First concrete actions

Perform these actions yourself, not as suggestions to the owner:

- Confirm the repository root, branch, Git status, interpreter, existing modules, dependencies, test commands, and available browser/emulator tools. Do not print credentials or inspect unrelated private files.
- Create an isolated project branch/worktree if needed to protect active work, respecting the repo's write boundaries. Never discard changes, switch an active checkout destructively, merge unrelated changes, push, or rewrite published history.
- Inventory architecture requirements into a durable feature ledger before implementation. Include foundation IDs F01–F12, investigation IDs I01–I08, and research IDs R01–R125 listed below. The ledger must preserve individual requirements even when several share code.
- Create project-specific progress, decisions, blockers, and validation records under `agent_state/ffn_observatory/`. If repository rules require shared-state entries, add minimal accurately scoped entries; do not replace existing state with this project.
- Run a baseline `make -C tests fast` if practical and record result/log. Diagnose existing failures separately from failures introduced by you. Do not silently lower test coverage or weaken unrelated assertions to make the suite green.
- Start the measurement contracts and small hand-computable fixtures immediately after the baseline/inventory. Do not spend the whole session producing more plans.

Use `.venv/bin/python` and project conventions. Make new server/UI dependencies optional and lazy-loaded so ordinary model training/tests do not require the web application. Keep generated runs, traces, notebooks containing private data, weights, datasets, ROMs, and toolchain outputs out of Git.

## 4. Durable state and recovery protocol

Create these project records:

- `agent_state/ffn_observatory/FEATURES.json`: machine-readable scope and implementation evidence.
- `agent_state/ffn_observatory/PROGRESS.md`: short current state, active task, blockers, next dependency-ready tasks, and live job details.
- `agent_state/ffn_observatory/DECISIONS.md`: decisions, alternatives rejected, rationale, and affected requirement IDs.
- `agent_state/ffn_observatory/VALIDATION.md`: commands, result labels, exit statuses, artifact/log paths, environment coverage, and limitations.
- `agent_state/ffn_observatory/BLOCKERS.md`: exact blocker, affected IDs, attempted remedies, evidence, independent work remaining, and what would resolve it.

Feature entry shape:

```json
{
  "id": "R57",
  "title": "Allowed-set stepper",
  "spec_section": "16.H",
  "status": "not_started",
  "dependencies": ["R25", "R27", "R63"],
  "capabilities": [],
  "implementation_files": [],
  "tests": [],
  "acceptance_evidence": [],
  "docs": [],
  "limitations": [],
  "last_verified_commit": null
}
```

Use states `not_started`, `in_progress`, `implemented_unverified`, `verified`, and `blocked`. `verified` requires an actual behavioral test/evidence entry, not code presence, a screenshot alone, or a successful import. Record adapter coverage separately; CPU-tested does not imply MPS-tested, primitive integer-tested does not imply end-to-end integer inference, and emulator-tested does not imply device-tested.

At a safe checkpoint: flush pending work, record Git status, update state, and record jobs by PID, command, resource budget, log, start time, and output path. Do not kill unrelated jobs. Never restart a completed expensive command simply because context was compacted.

After context reset/resumption: read this prompt, PROGRESS, feature ledger, recent decisions/blockers, and Git history/status; inspect the current task's code/tests; continue from the next unfinished dependency. Do not recreate the project or repeat earlier discoveries. If the execution platform forces a stop, leave an exact resumable checkpoint and truthful status; do not claim completion. On a subsequent continuation, resume automatically without re-asking permission.

## 5. Nonnegotiable numerical and observational contracts

Implement these first and protect them with regression tests:

1. A neuron is a hidden channel before its down projection, identified by model/layer/bank/expert/channel. It is not a residual dimension or weight.
2. Count actual **post-mask, post-quantization** finite hidden values with `abs(a) > epsilon`. Default epsilon is zero. Signed Stage 2 values can activate.
3. Eligibility is explicit valid/observation mask AND actual routed-expert selection. Existing sequence experts may compute on unrouted rows: never count those rows as routed opportunities.
4. Layer opportunities and bank opportunities are different denominators. Null is not zero. Unvisited, selected-but-zero, inactive-observed, missing capture, and unrouted are distinct states.
5. Anchors are a separate bank. Capture actual top-k mask/indices; never recompute tied top-k to reconstruct selection.
6. Keep quantization loss, endpoint occupancy, and proven clipping separate. Preserve adapter-specific order, scales, dtypes, zero points, and stage capabilities.
7. Ordinary observation must preserve outputs, return signatures, weights/buffers, and RNG behavior. Disabled instrumentation creates no telemetry tensors. Avoid graph retention.
8. Token contexts distinguish input position, predicted target position, logical source position, forward invocation, and runtime-origin insertion. Full-prefix generation has explicit repeat scope. Final sampled tokens have no activation until forwarded.
9. Exact integer counts survive batching, merging, persistence, and export. Use checked int64 storage and decimal strings over JSON where JavaScript precision would be lost.
10. Use stable mergeable moments; do not average batch means unweighted. Null capabilities remain null; never fill unavailable diagnostics with zeros.
11. The Stage 3 integer expert's differing ReLU/order semantics are reported, not silently repaired inside the profiler. Any numerical-model fix is a separately justified tested change.
12. Unknown models/capabilities fail explicitly. Do not fabricate multiple attention heads or an end-to-end integer model from isolated primitives.

Required fixture: a tiny batch with two experts and four neurons, padding, an unrouted computed expert, a selected-zero slot, a quantized-to-zero value, a clipped value, and a shared anchor. Hand-write expected counts and denominators. Add signed Stage 2 cases separately. Test no-op parity on CPU and MPS when actually available.

## 6. Build sequence: dependency-ready vertical slices

### Phase A — Contracts and exact offline collection

Implement identity/config/capability types, batch context, adapter registration, observation session, actual optional Stage 3 taps, reducers, and strict batch validation. Implement SQLite schema/migrations, atomic batch merge, manifest fingerprints, bounded trace writers, and CLI collect/inspect/export. Make one tiny synthetic collection produce a saved run that can be reopened without a model.

Verify duplicate-batch protection, skipped experts, null metrics, nonfinite policy, overflow policy, partial writes, crash recovery, orphan trace handling, and trace sampling independent of exact aggregates. Do not build chart-first over guessed data.

### Phase B — Protected data governance and early research prerequisites

Build R03 position labels, R46 paired gates, R47 shared evaluation broker, R48 committed hypothesis checks, split registry, and R52 access policy. Before any protected real-data use, enforce policy in readers and exporters. Build R63 copy-source alignment, R51 probe builder/freeze mechanism, and R118 per-row history. Synthetic fixtures prove protected-access rejection without touching the real held-out data.

Build R01/R02 failure records/classification, R32/R33 train/runtime and loss-mask inspection, and R25 constrained decoder with R57/R58 stepper/fallback records. Develop R26 oracle mode with explicit gold access and reporting. Implement actual early research mechanisms; proving them does not require consuming final-eval leases.

### Phase C — Local viewer and first complete user journey

Build the proposed local Python API and TypeScript viewer (or a documented equivalently suitable maintained stack). Real database-backed views must replace development mocks before verification. Show run selection, layer/expert/anchor selection, 3D bars, correct count height, null/zero states, hover, click details, controls, 2D heatmap, sortable keyboard-accessible table, export, and progress/error states. Serve locally; no cloud publishing is required.

Validate in an actual browser: start local service, open a captured run, change filters, inspect a known neuron, compare displayed values to database rows, scrub playback, export, reopen, test API/UI errors and a no-WebGL/table fallback. Capture screenshots as evidence but do not call a screenshot a numerical correctness test. Keep source data and implementation details out of ordinary product-facing flows unless needed to interpret a result.

### Phase D — Investigation capabilities and early priorities

Complete I01–I08 with real capture/query/UI behavior. Implement component trace capabilities and R10/R14/R12, R41, and R50. Complete the user's next wave R65/R66/R118/R54, then R76/R80/R83/R96. R66 must expose genuinely unsupported positional scoring as such on the current adapter while implementing the scorer for an adapter that provides the required structures; do not make up heads.

Maintain R98/R101/R109 throughout once their prerequisites exist. Integrate R49 evidence into reports and explain output. All mutating analysis (ablation, patching, steering, edits) stays in explicit context-managed experiment execution, never a read-only GET request.

### Phase E — Complete all remaining workbench features

Use each architecture entry's dependency and gate. Finish data diagnostics, attention/recurrent/copy analysis, controlled probes/directions, teacher-student comparison, calibration/retries, training-objective previews, mixtures/soups, optimizer diagnostics, dreaming, and statistics. Reuse trace/storage/intervention/evaluator services without collapsing separate acceptance requirements.

Build fully functional configurable mechanisms where experiment names lack an available authoritative algorithm. Validation must reject absent scientifically essential parameters; a generic adapter returning “not supported” for everything is not feature implementation. Synthetic real calculations can validate the algorithm without a costly training campaign.

Implement durable audit/monitor/budget/claim/agent-loop features without inventing autonomous training authorization. No monitor should recursively launch new experiments merely because it sees a warning. The implementation loop is autonomous; future research orchestration executes only its explicit frozen bounded specs.

### Phase F — Integer, emulator, packaging, and reproduction

Complete signed integer adapters, stage parity, actual end-to-end integer capability detection, overflow analysis, estimators, and size accounting. Wire available emulator build/replay/timing tools with project-compatible harnesses. Use real CEmu only when its dependencies/artifacts are available and authorized; otherwise complete host/harness tests and record the exact integration blocker. Do not copy proprietary ROMs or download unknown replacements.

Finish bundles, notebook exports, reproducible metric recipes, protected-data-aware bookmarks, config diffs, and all CLI help/docs. Offline saved-run inspection should not need the original model or private corpus. Commands that require those assets must say exactly what is missing.

### Phase G — Full acceptance audit and repair

Audit every F/I/R requirement against implemented behavior, automated checks, actual frontend behavior, and documented limitations. Search for TODOs, fake constants, placeholder results, unchecked success defaults, dormant code paths, broad exception swallowing, and tests that merely repeat implementation. Fix gaps and rerun affected checks. Continue until no achievable requirement is unfinished; do not stop because the first demo works.

## 7. Research safeguards are product requirements, not optional bureaucracy

- The 133-row selection split is not the final 150-row eval. Probe access is also restricted. Actual counts/hashes must be validated; do not hardcode historical accuracy as current fact.
- Use a shared broker with atomic candidate leases; aliases, exports, reproduction commands, crashes, and notebooks cannot bypass it. Final-eval views read authorized cached results.
- Freeze candidate, protocol, suite, decode mode, checkpoint, and split fingerprints before protected access. Failed attempts do not silently reset access. A “slightly renamed” candidate cannot evade content identity.
- Record selection reuse and probe disclosures. Do not pretend repeated adaptive testing has a fresh calibrated p-value.
- Hypotheses for real interventions/edits/training must be committed and match their working-tree bytes, with predictions and kill criteria. Do not create meaningless boilerplate just to pass the guard.
- Current paired gate is b−c ≥5 and one-sided exact sign-test p<0.1; final no-regression limits are 45-token loss ≤3.858, story loss ≤4.239, syntax ≥98%. Version these with their protocol; absent metrics mean pending, not passed.
- Do not allow sampled traces to reconstruct claimed exact counterfactual thresholds, attention, or inactive opportunities they did not record.
- Keep `[host]`, `[host-int]`, `[CEmu-standin-rom]`, and `[device]` honest. Label estimates, synthetic fixtures, and historical claims explicitly.
- Do not turn protected failures into dream examples, weight-selection gradients, bookmarked exploratory probes, teacher filtering thresholds, or recipe choices.
- Frozen held-out probes stay frozen. Adaptive bookmarks go to a separate exploratory pool with lineage.
- Drift, similarity, weight-only heuristics, and activity are diagnostics, not causal conclusions. Show uncertainty and evidence rather than confident explanations unsupported by measurements.

## 8. Mandatory verification matrix

Build meaningful automated tests around these classes of failure, then add each individual feature's architecture gate:

- **Numerical:** hand-computed counts, routing, masks, anchors, signed values, quantization transitions, moments, top-k ties, finite handling, overflow, and layer/bank denominators.
- **Parity:** disabled versus enabled observation, unchanged RNG/state/return values, integer byte equality, intervention cleanup after exceptions, identity patch/zero-scale controls.
- **Position correctness:** causal shift, EOS/padding, variable lengths, repeated prefixes, multi-character tokens, ambiguous number sources, and runtime origin.
- **Durability:** duplicate batches, transaction failure, interrupted trace write, checksum mismatch, missing shard, orphan exclusion, schema migration, and bounded queue behavior.
- **Policy:** forbidden split reads through every consumer, concurrent final leases, candidate aliases, hypothetical recovery, invalid hypothesis, notebook/bundle/explain bypass attempts.
- **Statistics:** exact paired tests and thresholds, bootstrap pairing, undefined cases, zero norms, missing metrics, reusable selection warnings, and distinctions between estimate/measurement/prediction.
- **UI:** displayed/database agreement, controls, keyboard operation, zero/unobserved/missing distinctions, chart axes, mode labels, fallback views, errors, live watermark consistency, and exports.
- **Integration:** CLI collect→persist→inspect→serve→compare→export→bundle→reopen with one small complete synthetic fixture; then explicit available adapter smoke tests without protected-eval consumption.
- **Performance:** bounded-state behavior as input grows; report actual collection overhead, peak memory, trace disk usage, API/browser scalability. The architecture's under-20% aggregate overhead is a target, not an invented result or excuse to drop correctness.

Use targeted tests after each change. Run `.venv/bin/ruff`/the repository test commands as appropriate. Run `make -C tests fast` at integration milestones and final handoff; follow the repo's before/after-main-merge requirement if merging. Browser build/type checks and tests must pass for frontend changes. Run emulator tests only in their supported environment; skipped environment coverage is a documented gap, not pass evidence. Do not rerun unchanged expensive suites without a reason, but never omit relevant final checks.

## 9. Blocker handling without repeated owner check-ins

Do not ask the owner to pick among routine implementation alternatives. Diagnose failures, consult authoritative docs/source, try a simpler compatible path, or isolate the blocked integration and continue independent work. After repeated equivalent tool/network failures, stop retrying that route and record evidence.

True blockers include unavailable hardware/ROM/runtime, inaccessible required assets, permissions that cannot be obtained by available policy-compliant means, or an absent algorithm definition essential to a specific experiment's scientific meaning. For each:

1. State the exact missing capability, not a vague “needs more context.”
2. Implement all testable surrounding behavior and validation using clearly labelled synthetic fixtures; never replace a real integration with a fake success.
3. Record affected acceptance gates and remaining independent work.
4. Continue all independent tasks automatically.
5. Surface a concise blocker report only when it actually prevents further meaningful progress or at a required platform checkpoint. Ask only for information/access that cannot be inferred or acquired and is truly needed.

Do not call the whole project complete if required acceptance gates remain blocked. Conversely, do not freeze all development while one hardware-dependent feature waits. Unsupported capabilities are accurate runtime responses but not a substitute for building requested implementations where feasible.

## 10. Deliverables and definition of done

Required deliverables:

- Working Python collection/reduction/persistence/adapter package and documented CLI.
- Working local API and browser UI with 3D/2D/table views and real saved-run data.
- All eight investigation extensions and R01–R125 implemented to their declared support/capability contracts.
- Real numerical/statistical algorithms, experiment orchestration, policy enforcement, and reproducible saved evidence—not static screens or fake example results.
- Optional dependencies isolated and pinned, with install/build/start instructions.
- Tests covering the feature gates, a deterministic synthetic end-to-end demo, and measured overhead evidence.
- User quickstart, CLI reference, schema/capability docs, troubleshooting, protocol explanation, and exact reproduction commands.
- Completed feature ledger, validation report, known limitations, and a cleanly scoped Git history with no private/generated research assets committed.

A feature is verified only when its concrete acceptance gate passes and the user-facing/CLI entry point invokes its real implementation. Shared helper coverage alone is insufficient. A feature can be verified for a documented supported adapter while another promised adapter remains blocked, but the aggregate project status must retain that outstanding work.

Final response must be concise and self-contained: what works, exact launch/demo commands, where docs/ledger live, tests run with their results, measured versus skipped environment coverage, commits, and any remaining blockers. Do not claim “all done” based on feature-name counts or command help output. Do not ask whether to proceed with an unfinished ordinary task; continue working instead.

## 11. Complete scope checklist

Use these IDs as the minimum inventory, not a replacement for the architecture's detailed requirements.

### Foundation

- F01: Identity, topology, configuration, capability declarations, fingerprints.
- F02: Validity/observation masks, token scopes/origins, routing and anchor accounting.
- F03: Exact activation/selection/sign counters, mergeable moments, finite/quantization diagnostics.
- F04: Stage 3 sequence and legacy instrumentation with numerical parity.
- F05: Stage 2/integer adapters and explicit stage/representation semantics.
- F06: Durable SQLite aggregates, bounded Parquet traces, migrations, manifests, crash handling.
- F07: CLI loading, collect/inspect/export, sampling, budgets, provenance.
- F08: Read-only local API, consistent snapshot/watermark, bounded live refresh.
- F09: Interactive 3D bars, alternate metrics, controls, details, accurate zero/missing states.
- F10: 2D heatmap, accessible sortable table, export, fallback and error flows.
- F11: Numerical/integration/browser tests, memory bounds, measured overhead.
- F12: Installation, quickstart, schema/CLI/capability docs, complete offline demo.

### Investigation extensions

- I01: Token-by-token playback.
- I02: Aligned prompt comparison.
- I03: Activation pipeline inspector.
- I04: Expert health dashboard.
- I05: Checkpoint comparison.
- I06: Controlled neuron/expert ablation.
- I07: Bounded co-activation analysis.
- I08: Reproducible investigation bundles.

### Research features

The following titles are copied from the architecture; read each full entry, dependencies, and gate there.
- R01: ★ Failure browser.
- R02: ★ Auto failure classifier.
- R03: ★ Per-position labels.
- R04: Error curves.
- R05: Minimal-pair generator.
- R06: Operator confusion matrix.
- R07: Paraphrase sweep.
- R08: Training-coverage lookup.
- R09: Split leak checker.
- R10: ★ Direct logit attribution.
- R11: Logit lens.
- R12: ★ Activation patching.
- R13: Head-level patching.
- R14: ★ Attention view.
- R15: Attention knockout.
- R16: Copy operator inspector.
- R17: minGRU state inspector.
- R18: Linear probes with control task.
- R19: Direction finder.
- R20: Steering sweep.
- R21: Input saliency.
- R22: Router on errors.
- R23: Teacher versus student divergence.
- R24: Margin calibration.
- R25: ★ Constrained decoding simulator.
- R26: ★ Oracle-copy ceiling.
- R27: Decode-mode axis.
- R28: Inference knob sweep.
- R29: Weight-edit preview.
- R30: Edit sweep runner.
- R31: Retry rule simulator.
- R32: ★ Loss-mask visualizer.
- R33: ★ Train/runtime tokenization parity.
- R34: Data mixture explorer.
- R35: Per-token learning curves.
- R36: Forgetting tracker.
- R37: Error-gated loss preview.
- R38: Verified dream generator.
- R39: Checkpoint interpolation and soup evaluator.
- R40: Noise floor tool.
- R41: ★ Integer parity diff.
- R42: QAT versus integer accuracy gap.
- R43: Accumulator overflow check.
- R44: Kernel cycle estimate.
- R45: Size budget view.
- R46: ★ Paired gate calculator.
- R47: ★ Eval lockout ledger.
- R48: ★ Hypothesis stamping.
- R49: Findings ledger.
- R50: ★ `explain` command for agents.
- R51: ★ Probe split builder.
- R52: ★ Split access guard.
- R53: Wild-probe audit report.
- R54: ★ Overfit monitor.
- R55: Bucket taxonomy editor.
- R56: Selection reuse counter.
- R57: ★ Allowed-set stepper.
- R58: ★ Fallback browser.
- R59: Constant set miner.
- R60: Class migration view.
- R61: Constraint golden-vector exporter.
- R62: Constrained step cost estimate.
- R63: ★ Copy-source aligner.
- R64: Pointer-hit curves.
- R65: ★ Single-digit probe writer (D2.1).
- R66: ★ Weight-only copy-head scorer (D2.2).
- R67: Budget ladder runner.
- R68: Pointer-supervision preview (E041b).
- R69: Shuffled-target control generator.
- R70: Slot-token rewrite previewer (E041).
- R71: Tokenizer piece usage stats.
- R72: Keyed memory simulator (E046).
- R73: Ambiguity flagger.
- R74: Token weight inspector (E040b).
- R75: Bucket weight calculator.
- R76: ★ On-policy rollout viewer (E040c).
- R77: On/off-policy mix meter.
- R78: Rollout diversity meter.
- R79: Optimizer comparison panel (E040d).
- R80: ★ INT8 clamp tracker.
- R81: Gradient-alignment scorer (MASS-lite).
- R82: Bucket gradient conflict matrix.
- R83: ★ Neighborhood generator.
- R84: Dream round ledger.
- R85: Soft-decay schedule viewer.
- R86: Round stop advisor.
- R87: Dream trial runner.
- R88: Evaluator fuzzer.
- R89: Branch tree view.
- R90: Quadratic mixture fit.
- R91: Recipe archive.
- R92: Branch alignment matrix.
- R93: Per-layer learning-rate tier configurator.
- R94: Dust cost estimator.
- R95: Dust reward trace.
- R96: ★ Injection parity diff for training data.
- R97: Decode-mode consistency matrix.
- R98: ★ Experiment DAG view.
- R99: Provenance tag linter.
- R100: Kill-criterion auto-checker.
- R101: ★ Prediction scoreboard.
- R102: Jaccard stuck detector.
- R103: Strategy arm bandit dashboard.
- R104: Four-monitor panel.
- R105: Sandbox budget meter.
- R106: agent_state dream-pass runner.
- R107: Crash signature aggregator.
- R108: Log compressor.
- R109: ★ Claim checker for plan docs.
- R110: Verification hierarchy runner.
- R111: CEmu full-model token timing.
- R112: Kernel versus in-model comparison.
- R113: Replay parity (requested as “on-device replay”).
- R114: Reply latency model.
- R115: Flash/archive size diff.
- R116: Bootstrap confidence intervals.
- R117: Power calculator.
- R118: ★ Per-row history ledger.
- R119: Flip-flop row flagger.
- R120: Effect size view.
- R121: Run config diff.
- R122: Bookmark pipeline.
- R123: Reproduce-this-number action.
- R124: Notebook export.
- R125: Teacher failure/confidence browser.

## 12. Begin now

Inspect the actual checkout, build the durable inventory, run the baseline checks, and implement the first exact measurement slice. Continue the work loop through the dependency graph. Do not wait for another message to start, stop at the next milestone, or substitute more planning for implementation.

## 13. Required implicit-state audit

Read architecture section 18 before implementation. It applies across all phases, features, and final completion checks. Build a machine-readable transition catalog covering every state-register entity, with guards, transactions, retries, ownership, timeouts, cancellation, recovery, and user-visible states. Link it to F/I/R requirements and real transition tests. Add `agent_state/ffn_observatory/STATE_COVERAGE.md` with covered transitions, fault-injection evidence, and outstanding gaps.

Never collapse completion, completeness, verification, access, and scientific outcome into a single success flag. Exercise crash windows, duplicate retries, stale worker commits, out-of-order UI responses, partial traces, undefined statistics, revoked access, and failed intervention cleanup. New behavior must extend the catalog when it creates a new state. Final acceptance requires the state-coverage audit as well as all feature gates. The earlier “Begin now” instruction includes this audit; it is not an optional follow-up.

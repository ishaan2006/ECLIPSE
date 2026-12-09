# Orca coordinator prompt: execute ECLIPSE effort categories 1 and 2

Copy this whole file into the Orca agent that will coordinate the campaign. This is an execution request for that agent, not merely a request to make another plan. The author of this file has not started the campaign.

## Mission and owner intent

You are the Orca coordinator for ECLIPSE. Implement, run, verify, and save the results of **all 51 experiments in effort categories 1 and 2**, defined explicitly below. Maximize useful agent parallelism to finish quickly. The owner permits retraining and is willing to run many experiments. Do the work you can execute on the Mac yourself rather than handing the owner a pile of commands.

Repository/assets root: `/Users/ishaandixit/TIG1` (also `~/TIG1`). Authoritative experiment definitions: `ECLIPSE_AI_IMPROVEMENTS.md`, particularly sections 25–27. This prompt also includes the selected definitions verbatim at the end. If the document changes, record its revision and resolve substantive differences explicitly before executing affected work.

The required outcome is an evidence-backed experimental campaign, not 51 implemented scripts, 51 smoke tests, or a new idea list. Negative results count when measured correctly. Missing dependencies, unrun arms, unavailable hardware, and failed execution do not count as completed experiments.

Do not automatically enter the old Stage 3 autonomous task loop. This campaign's scope is the 51 IDs below plus their minimum necessary prerequisites. Preserve the project's evidence/integer/reference conventions. Do not run the old Claude driver or change its chain state. Use the owner's existing configured agent subscriptions; do not incur new paid API/cloud costs without explicit authorization. Do not push or publish results externally.

Ask the owner if a promising direction has a real blocker that needs their choice or resources. Continue independent work while waiting. Routine code choices, worker assignments, local experiments, and reversible fixes do not need repeated permission. Do not silently replace general chatbot quality with math-only quality; report both where relevant.

## 1. Exact scope: 51 unique experiment IDs

Effort category 1 — 8:

`D002 D004 D014 D017 T034 T043 T044 T045`

Effort category 2 — 43:

`D001 D003 D005 D006 D007 D009 D011 D012 D013 D015 D016 D018 D019 T001 T003 T006 T007 T008 T009 T019 T025 T027 T035 T036 T038 T039 T040 T041 T042 T046 T047 T048 T049 T050 T051 T059 T060 T061 T063 T070 T074 T076 T077`

Expand these into a machine-readable campaign manifest. Assert that the union has exactly 51 unique IDs, that each appears in the source document, and that every ID has exactly one owning lane. Categories describe preparation effort, not scientific priority. Some experiments need new code despite being in category 2.

Do not execute all 116 experiments from the larger catalog. Implement only necessary support for selected experiments. If a selected comparison needs another architecture or service, implement the minimal valid prerequisite and record the dependency; do not quietly turn this into the entire category 3–6 campaign.

## 2. Read before dispatching

Read repository instructions and the current experiment definitions, then inspect:

- `PROJECT_DISCOVERIES.md` and its section 11 evidence audit. Do not use X40/X42/X45 headline numbers as established measurements.
- `docs/STAGE3_CONTEXT.md`, the relevant runbook procedures, `agent_state/STAGE3_PROGRESS.md`, current git status/history, and current assets. State summaries may be stale; inspect code and evidence when they disagree.
- `train/configs/stage3_final.json`, `train/stage3_model.py`, the integer reference/exporter/packer, and the training/evaluation entry points used by a lane.
- `experiments/E048_deployed_decode_mode/README.md`, its conclusions, and `tools/measure_stage3_decode_modes.py`.
- Existing memory/kernel benchmark sources only for lanes that use them.

At the prompt's preparation time, the baseline Python environment, checkpoint, and tokenizer existed. `calc/infer_stage3_chat` contained only a header, not a complete calculator executable. Recheck these facts; do not pretend full-model calculator timing exists. Component CEmu harnesses do exist.

Read the available `orchestration` and `orca-cli` skills and load their version-matched guides from the resolved Orca executable. Resolve it using `ORCA_CLI_COMMAND` if present, otherwise the platform rules in the skill. Use that same executable throughout. Also load `references/coordinator-loop.md`, `references/placement-and-remote.md`, and recovery guidance when its gate applies. Never invent an `agy` agent identifier or unsupported CLI switches: use the installed/configured agent runtime or an explicitly available worker type.

## 3. Real Orca orchestration, with durable ownership

Use Orca's supervised workers and Task/Dispatch IDs. Do not substitute bare subprocesses running agents or an unrelated subagent system for the requested Orca swarm.

1. Create an Orca Run for this campaign and dependency-aware Tasks for the shared platform, lane work, execution batches, integration, and review.
2. Use `worker-start` for ready tasks. Give each worker a self-contained spec: IDs, exact acceptance tests, editable paths, dependencies, resource rules, artifact paths, and required evidence.
3. Use current-workspace workers only where their writes cannot conflict. For shared model/compiler edits, use Orca-managed isolated worktrees; let Orca create them rather than manually creating checkouts. Keep worker changes inside their assigned worktree and campaign outputs inside `~/TIG1`.
4. Let Orca resolve worker availability and use defaults unless the owner specifies a model. Maximize active independent workers within actual concurrency, account, memory, and context limits. Do not invent capacity or repeatedly attempt launches beyond it.
5. When all currently ready workers are dispatched and there is no coordinator work, yield as the orchestration guide requires. Orca wakes you with reports/questions. Do not poll worker terminals or run mailbox-consuming watch loops. Yielding to receive worker results is not declaring the campaign complete.
6. Reply to worker questions through the supported Orca messaging commands. Answer from the brief where possible; ask the owner only for a genuinely unresolved choice.
7. Inspect reported evidence, integrate completed support, release dependent tasks, and keep workers supplied with ready work. A worker report that says it failed is a failure, not Task completion of the scientific objective.
8. Follow receipt `next` instructions and recovery guidance. Do not re-launch a possibly running worker or job merely because it is silent.

The coordinator owns the registry, aggregate results, merges, and final report. Workers own their assigned implementation and per-run outputs. An independent reviewer verifies results and scoring without modifying the producer's artifacts.

## 4. Concurrency: parallelize engineering, schedule expensive compute

The optimization target is completed trustworthy experiments per wall-clock hour, not the number of simultaneous processes.

- Create all lane tasks up front. Initially activate as many independent preparation lanes as Orca actually supports, prioritizing platform, easy discovery, model prerequisites, numerical services, and compression.
- If 8–12 coding/research workers are actually available and lightweight enough, that is a useful starting range, not a promised capacity or a requirement. With fewer slots, keep a ready queue and reuse workers. Account for worker context cost as well as host memory.
- Begin with **one heavy MPS training/evaluation job** at a time on this shared Mac. Increase heavy-job concurrency only after a short measured throughput/memory comparison shows greater aggregate throughput without swapping, failures, or interference. Do not let every worker launch a training process.
- Begin with **one timed CEmu benchmark** at a time. Use an isolated output directory and emulator state for each job. Keep conflicting builds and timing jobs separate. Measure host wall time separately from emulated cycles/ticks.
- Bound CPU evaluation parallelism after checking actual cores and memory. Prevent each worker's numerical libraries from independently claiming all cores. Use a measured worker/thread limit.
- Run coding, data preparation, light tests, independent review, and report assembly while the accelerator is busy.
- Prefer an atomic filesystem lock/admission mechanism for the resource queue, with run ID, PID, start time, owner, and a durable job record. On a stale-looking lock, verify process identity/liveness before recovery; do not kill unrelated jobs or infer exit from an old log alone.
- Each long job needs logs, a unique checkpoint directory, periodic resumable checkpoints, and a machine-readable terminal outcome. A background PID by itself does not prove successful completion.
- Only the coordinator changes shared dependency environments. Workers may read shared immutable assets but must not mutate shared checkpoints, tokenizers, datasets, or installed packages.

## 5. Eleven lanes, with exact ownership

These are logical work packages, not a demand to run eleven agents or eleven training jobs at once. Split implementation, execution, and review into separate Tasks as useful. The ownership union must remain exactly the 51 selected IDs.

| Lane | Owned experiments | Work and dependencies |
|---|---|---|
| A — Input/generalization discovery | D002, D003, D004, D014, D017, D019 | Paired number/notation/wording probes, constraint reachability, token cost, owner-task portfolio. Starts after dataset/scorer interfaces; no training required for initial baseline tests. |
| B — Integer state/search/cache discovery | D005, D006, D007, D015, D016 | Long sessions, precision, incremental-state resolution, actual weight access traces, bounded program search. Separate simulation from measured CEmu work. Depends on integer adapter and explicit reset/state contracts. |
| C — Capacity and architecture | D001, D009, D018, T007, T008, T009, T019 | Width/depth and expert-count configs, data/capacity curves, smallest task models, train/test compute tradeoffs. Supplies working shapes to other training lanes; use shared training queue. |
| D — Lightweight engines and knowledge | D011, D012, D013, T076, T077 | Cheap features, parser-quality upper bounds, definitions/retrieval/cache, prototype/tree/bounded automaton controls. Own compact knowledge fixtures and preserve unknown-query cases. |
| E — Weight storage and installation | T001, T003, T006, T070 | Precision allocation, exception/scaling formats, independent compressed blocks, sector-aware packing. Requires round-trip integer validation; CEmu component/install tests where specified. |
| F — Tokenizer and attention | T025, T027, T061, T063 | Vocabulary/domain weighting, digit/rare-name boundaries, KV precision/key widths, positional bias and few-position retrieval. Frozen tokenizer versions per arm; coordinate model APIs with C. |
| G — Training objectives and distillation | T034, T035, T036, T038, T039, T040, T041, T042 | Distillation, teacher variation, margin/curriculum, preference/length/action objectives, disposable heads. Depends on shared trainer, verified targets, and stable candidate configs. |
| H — Training distribution | T043, T044, T045 | Coverage/length curriculum, wording/noise/distractors, explanations/corrections/replay. Own immutable data transforms; do not edit a dataset in use by another lane. |
| I — Numeric services | T046, T047, T048, T049, T050, T051 | Dimensions/conversions, rational/decimal arithmetic, systems/roots, functions/probabilities, intervals/chemistry. Host references first, component CEmu ports next. Can advance while model training waits. |
| J — Termination and repetition | T059, T060 | Finish-head comparison and task-aware repetition handling, including valid repeated digits/actions. Coordinate minimal model/runtime hooks with platform owner. |
| K — Nonlinearity tables | T074 | Domain/range-checked table alternatives, approximation error, flash/RAM placement, integer/CEmu timing. Coordinate with I/E to share table and memory infrastructure without conflicting edits. |

In addition to these lanes, assign:

- **Platform owner:** campaign manifest, immutable dataset/version helpers, scoring contracts, run directory layout, queue/locking, result aggregation, baseline reproduction. No scientific experiment IDs are reassigned to this owner.
- **Independent reviewer:** inspect scorer validity, leakage, integer arithmetic, timing setup, resource accounting, and whether reported runs actually happened. Review continuously, not only at the end.
- **Coordinator/integrator:** merge supported interfaces, resolve conflicts, maintain authoritative statuses and release execution batches.

## 6. Phases and dependency plan

### Phase 0 — Inventory, baseline, and bounded design decisions

Record git state, source-doc hash, configured identity, Python/dependency versions, hardware memory, MPS availability, compiler/CEmu presence, free disk, and existing background jobs. Preserve unrelated work. Inspect checkpoint/data/tokenizer hashes and establish immutable baseline paths. Run applicable baseline tests; isolate relevant failures rather than silently ignoring them.

Reproduce the E048 deployed-decode baseline with the actual documented flags and dependencies, writing to a NEW campaign directory. Begin with a small smoke subset, then the complete development reproduction. Never overwrite historical E048 results. A different count or output is a discrepancy to investigate, not a reason to edit expected results.

Freeze a minimum interface for each result: input identity, expected semantic result, model output/program, decode mode, correctness/error type, timing domain, format/config hashes. Require every lane to adopt it. Do not build an elaborate generic framework before a first end-to-end run succeeds.

Create the manifest for all 51 experiments immediately so dependencies and unstarted items remain visible. Commit experiment hypotheses/configurations before their runs. Record the arm grid and primary metric; do not rewrite the hypothesis after seeing outcomes.

### Phase 1 — Run easy discovery while building prerequisites

Release A plus lightweight work from B/D/H/I/K. Prioritize D002, D004, D014, D017 for early evidence. In parallel, C/E/F/G/J implement required interfaces, model variants, and smoke tests without claiming accelerator time until admitted.

D019 needs real owner-relevant requests: use already owner-supplied examples with provenance. If there are too few, request a representative task list while other work continues. A curated proxy can be reported as a proxy but does not fulfill the claim of measuring the owner's actual request distribution.

For datasets, start with existing permitted sources, deterministic programmatically checked math transformations, and explicit provenance. Do not silently consume paid generation services, invent a teacher source, or copy evaluation targets into training. If a teacher/model/data requirement is unavailable, finish the locally available arms, document the missing comparison, and ask with the concrete alternatives.

### Phase 2 — Screen shapes, representations, and storage

C establishes feasible small configurations and throughput. E checks complete storage budgets. F estimates tokenizer/prompt step changes before scheduling all retraining. D tests compact non-generative baselines. I/K produce reference-validated services/tables and component timings.

Use short pilot runs to reject crashes, overflow, impossible storage, and obviously inadequate models. A pilot is not final evidence for a subtle quality claim. Screen approximately 12–24 feasible architecture configurations initially, then extend when results justify it. Do not take the full Cartesian product of every width/depth/tokenizer/precision/objective by default.

For D001/D009/D018, record distinct equal-data, equal-token, and equal-training-compute comparisons rather than conflating them. For tokenizer changes, include raw-text-equivalent comparisons; equal token count can mean different training exposure.

### Phase 3 — Execute full selected comparisons

Release all ready runs through the shared queue. Reuse a baseline result across experiments only when checkpoint, inputs, preprocessing, RNG, decode semantics, precision, and measured environment match. Reuse evidence by hash, never by a similar-looking filename.

G/H/J run objective and data comparisons on stable model definitions. C completes the three-seed shape finalists. F completes tokenizer/attention retraining and integer export. E/I/K complete required component CEmu work. A/B/D complete fresh held-out discovery studies and artifact summaries.

Every arm named in a selected specification must have one of: measured result, formally justified infeasibility with supporting bounds, or an explicit unresolved blocker. Do not drop an arm because its first result is inconvenient. Hypothesis falsification is a legitimate scientific result; unrun work is not.

### Phase 4 — Review, rerun only material gaps, and save

Have a different worker review each completed family. Check per-example outputs, training exposure, new split construction, task semantics, actual measured domains, and statistical claims. Replay a deterministic sample and validate artifact hashes. Rerun expensive sweeps only for a concrete defect or contradiction.

Integrate tested code into the coordinator branch, then merge locally according to repository procedure. Only the coordinator merges into main; run the required fast suite before and after each main merge. Keep runner/code commits separate from large local outputs. No remote push.

Produce the final consolidated report and inventory. Keep working on every unblocked selected item until it is resolved. If externally blocked items remain, report the campaign as partial with exact questions; do not say all 51 are done. Do not mark an experiment complete merely because its code was merged.

## 7. Scientific acceptance and honest completion

Use the common contract in the experiment catalog, with these additional safeguards:

- The existing 133-row split is for development/reproduction. Keep a newly frozen family-disjoint final set private from tuning. Do not repeatedly open the original final evaluation for every arm.
- Paired variants are correlated. Report base-problem-level uncertainty; do not inflate sample counts by treating eight variants of one question as eight independent problems.
- Training finalists should have at least three seeds unless a measured feasibility bound ends that arm. Preserve per-seed results; do not report only the best seed.
- For exact optimizations, require byte-for-byte integer-reference agreement including intermediate checks where feasible. For changed models, report task quality and export behavior; identical old-model outputs are not required.
- Timing must include setup/table construction/unpacking where the workload pays it. Keep host wall time, emulator ticks/cycles, and device timing in separate fields. Never transplant GPU or host speedups to the calculator.
- A cache simulation is not a measured cache implementation. Estimated total model time is not full Stage 3 timing. Do not rely on a missing full-model executable to fabricate end-to-end results.
- T001/T003/T006/T046–T051/T061/T063/T070/T074 and other relevant IDs need the format/tool/component implementation implied by their specification. Build minimal reference-backed CEmu harnesses when needed. A host-only arm stays host-complete/device-pending rather than silently fulfilling its C requirement.
- No physical-device test is required by these categories. T096 is out of scope. If an OS-service comparison genuinely cannot run with the available ROM/API, record that exact missing arm and continue its independent portable controls.
- Primary thresholds come from pre-registered hypotheses. Preserve nondominated quality/latency/storage tradeoffs. Do not automatically reject useful specialists based only on overall average scores.

Track experiment state and scientific outcome separately:

`state`: queued, implementing, ready, running, reviewing, completed, blocked, failed.

`outcome`: supports_hypothesis, falsifies_hypothesis, inconclusive, not_yet_measured.

Also track arm-level verification domains, required domains still missing, seed count, baseline identity, and comparison coverage. “Completed / falsifies_hypothesis” is valid. “Completed / not_yet_measured” is invalid. A blocked experiment remains unresolved even if all its available arms are saved.

## 8. Storage, reproducibility, and surviving compaction

Choose a unique campaign ID, for example `cat12_<UTC timestamp>_<short revision>`. Use collision-free arm/seed/attempt IDs. Never overwrite an earlier attempt.

Version-controlled lightweight evidence/code:

```text
experiments/category12/<campaign_id>/
  README.md
  campaign_manifest.json
  decision_log.md
  hypotheses/<experiment_id>.md
  configs/<experiment_id>/<arm>.json
  summaries/<experiment_id>.md
  results_summary.csv
  artifact_inventory.json
  FINAL_REPORT.md
```

Local large/private execution outputs, excluded from git:

```text
build/category12/<campaign_id>/
  assets_manifest.json
  jobs/
  datasets/
  runs/<experiment_id>/<arm>/<seed>/<attempt>/
    config.json
    command.txt
    environment.json
    stdout.log
    stderr.log
    training.json
    predictions.jsonl
    metrics.json
    resource_budget.json
    timing.csv
    checkpoint_manifest.json
    checkpoints/
    terminal_status.json
```

Validate git-ignore coverage before creating large artifacts. Keep datasets, model weights, ROMs, OS files, toolchains, private conversation text, and bulky traces out of commits. Lightweight summaries must point to absolute or repository-relative artifact locations plus checksums so the owner can find the actual outputs. Preserve raw data needed to substantiate a claim; do not retain only a screenshot or narrative summary.

The coordinator alone updates the campaign manifest and aggregate report. Workers write lane-owned files and their own immutable per-run directories, then report paths/hashes through Orca. Use atomic file replacement for small registries. If updating general `agent_state` is necessary, only the coordinator does it and preserves unrelated ongoing tasks.

After each meaningful result, save status, next ready tasks, active job owner/PID/log/checkpoint, and decisions. After compaction, re-read the campaign manifest, latest summaries, git history, and Orca state before dispatching anything. Avoid duplicated jobs by checking durable run records and worker receipts.

## 9. Worker briefing template

Use this template for each lane/task, filling every field:

```text
You are an Orca supervised worker for ECLIPSE category 1–2 execution.
Campaign: <ID>. Task/Dispatch: follow the Orca preamble.
Assigned experiment IDs: <exact IDs and full copied definitions>.
Goal: implement AND run the assigned comparisons; save real evidence.
Allowed code paths/workspace: <explicit ownership>.
Read-only assets: <versioned baseline paths and hashes>.
Dependencies/interface versions: <exact released prerequisites>.
Resource admission: <queue and lock protocol>; no independent heavy-job launches.
Output root: <unique campaign/experiment/arm/seed/attempt path>.
Required domains and acceptance: <H/I/C, seeds, arms, thresholds, parity criteria>.
Tests: <focused meaningful tests and baseline compatibility>.
Do not edit coordinator manifests, other lanes, historical results, or shared assets.
Do not merge main, push, or report an estimate as a measurement.
Report blockers promptly through Orca ask/send; continue independent owned work.
On completion report code revision, commands, tests, hashes, results, failed arms,
resource use, artifact paths, open blockers, and the next useful experiment.
Use the installed guide's worker_done procedure. A failed command that prevents
measurement is a failed/unresolved run; a correctly measured losing arm is a result.
```

## 10. Final delivery and stop condition

Deliver:

1. **Coverage table for all 51 IDs:** status, arms executed/required, seeds, H/I/C domains reached, primary result, evidence path, blocker if any.
2. **Working code and exact reproduction commands**, with source/data/model versions and resource prerequisites. Distinguish smoke commands from complete runs.
3. **Saved raw results and checkpoint manifests**, plus checksums and a machine-readable artifact index under `~/TIG1`.
4. **Consolidated findings:** what improved quality, reduced storage/time, failed, or remains uncertain; include regressions and negative results.
5. **Deployment implications:** specific candidate configurations and measured component costs, without claiming an unmeasured full calculator implementation.
6. **New ideas supported by discoveries**, each tied to experiment evidence. These are follow-up proposals, not an automatic expansion of this campaign.
7. **Open owner questions**, limited to genuine unresolved blockers, with concrete alternatives and measured costs.
8. **Final git/checkpoint state:** local commits, test results, running jobs if interrupted, and exact resume instructions. Do not delete useful worktrees/artifacts until evidence is safely integrated and indexed.

The campaign is complete only when all 51 selected specifications have their required comparisons and evidence resolved. A valid negative finding resolves an experiment; a genuine external blocker permits a clearly labeled partial report, not a false success claim. Do not stop at “the swarm is launched,” “the runners are ready,” or “smoke tests pass.” Follow Orca's required yielding behavior while waiting for workers and resume on their reports.

Start by checking the repository and orchestration capabilities, writing the 51-ID manifest, assigning shared platform ownership, and dispatching the first independent preparation workers. Then execute this plan.

## Appendix: selected experiment definitions

These are copied from the improvement catalog at prompt preparation time. They preserve the intended arms and evidence requirements; do not reinterpret them from their short titles alone.

### Effort category 1

- [ ] **D002 — Number-renaming consistency [H/I; ADAPT].** For each base problem, independently substitute valid operands of different lengths and digit patterns without changing its semantic operation. Include negative/zero values only when the task permits them. **Return:** correct operation, operand binding, and final result for each paired variant. **Decision:** distinguish number-pattern memorization from understanding; a robust operation with fragile digits suggests payload-based execution.

- [ ] **D004 — Equivalent numeric notation [H/I; ADAPT].** Express compatible quantities as integers, padded digits, decimals, words, and scientific notation; vary spacing independently. Preserve distinctions such as significant figures or identifiers where they matter. **Return:** tokenizer output, normalization changes, and answer equivalence. **Decision:** whether deterministic normalization can replace expensive retraining.

- [ ] **D014 — Constraint exclusion audit [H/I; ADAPT].** On a fresh labeled set, identify correct actions excluded by the deployed number/grammar constraints, including implicit constants and inferred quantities. **Return:** exclusions, false allowances, and empty-set events. **Decision:** distinguish model failures from a constraint that makes the right answer unreachable.

- [ ] **D017 — Token and phrase cost distribution [H/I; ADAPT].** Count prompt and answer pieces by task, including boundaries and injected results. Evaluate alternative encodings offline before retraining. **Return:** total neural steps per completed task and the fraction attributable to formatting, digits, and useful semantic decisions. **Decision:** which representation changes offer substantial savings.

- [ ] **T034 — Logits versus sequences.** Compare existing token-level distillation, concise sequence targets, and a mixture at equal accepted data exposure. Return final-answer quality, valid alternative solutions, and language retention. **Ideas:** I052.

- [ ] **T043 — Coverage and extrapolation.** Compare ordinary sampling with factorial task coverage and a length curriculum, using grouped held-out families. Return exact answers by unseen structure and length, not only average training loss. **Ideas:** I111, I112.

- [ ] **T044 — Hard language and distractors.** Add operator-order/negation pairs, realistic keypad noise, and irrelevant quantities in separate equal-size data arms. Return paired consistency and failures where correction should be requested. **Ideas:** I113, I114, I115.

- [ ] **T045 — Explanations, corrections, replay.** Test short sufficient explanations, multi-turn correction training, and replay fractions 0/25/50/75% independently. Return arithmetic gains and retained general-chat quality; choose the mixture from validation, not the final test. **Ideas:** I116, I117, I118.

### Effort category 2

- [ ] **D001 — Data × capacity learning surface [H; ADAPT].** Compare approximate 50K/100K/250K/500K/1M-parameter students, keeping the current larger model as a reference. Use nested 10%/30%/100% subsets of the available training corpus, sampled by template family. Report equal-token and equal-host-compute results separately. **Return:** task-specific learning curves and training/validation gaps. **Decision:** data-limited, capacity-limited, optimization-limited, or still inconclusive; propose growth only where the curves support it.

- [ ] **D003 — Wording × composition generalization [H/I; NEW].** Build four cells: familiar wording/familiar operation composition, new wording/familiar composition, familiar wording/new composition, and both new. Hold out full families. **Return:** task success and failed program structures in each cell. **Decision:** whether to improve the language front end, program composition, or both.

- [ ] **D005 — Long-session endurance [H/I; NEW].** Run 10/50/200-turn conversations with topic switches, corrections, irrelevant turns, and explicit resets. Compare deployed integer state to the corresponding higher-precision execution under the same reset contract. **Return:** first failure turn, state range bounds, stale-fact errors, peak memory, and latency growth. **Decision:** test a state-format or reset redesign if errors accumulate with session length.

- [ ] **D006 — Trace-driven cache break-even [I/C; NEW].** Capture actual weight-address requests and simulate 0/2/4/8/16/32 KiB caches before implementing finalists. Include cold starts and changing experts. **Return:** bytes copied/read, reuse distance, eviction cost, and measured time for the best two layouts. **Decision:** select useful cache capacity rather than assuming more RAM caching helps.

- [ ] **D007 — Precision allocation by component [H/I; ADAPT].** Vary recurrent state, residual stream, attention values, and intermediate outputs one component at a time. Use only formats with explicitly defined ranges; then test a few interactions. **Return:** exact task regressions, memory changes, and integer error growth. **Decision:** identify where bits buy capability rather than treating every tensor alike.

- [ ] **D009 — Minimum model by task [H/I; ADAPT].** Evaluate small models separately on arithmetic interpretation, conversion, definitions, corrections, explanation, and open-ended text. Give each task its own success criterion. **Return:** the smallest successful size per task and unsupported-task behavior. **Decision:** whether a collection of tiny specialists is preferable to one general model.

- [ ] **D011 — Cheap-feature task predictability [H; NEW].** Compare character/word features plus linear classifier, shallow tree, and small neural encoder for task/operand-role prediction. **Return:** held-out wording accuracy, abstention quality, bytes, and estimated operation counts. **Decision:** determine whether some neural layers can be replaced by a small front end.

- [ ] **D012 — Representation lower bounds [H; NEW].** Train small classifiers to choose operations from raw text versus structured quantities and role labels supplied by an independently checked parser. This is an upper-bound study of front-end quality, not deployable oracle input. **Return:** the gap between the two inputs. **Decision:** whether investing in parsing is more promising than scaling the decoder.

- [ ] **D013 — Knowledge placement crossover [H/I; NEW].** Compare memorizing a fixed set of definitions in weights, retrieving them from a compressed index, and using a hybrid, at equal total installed-byte budgets. Test paraphrases and unknown entries. **Return:** factual accuracy, lookup/generation steps, and complete storage accounting. **Decision:** where additional facts should live.

- [ ] **D015 — Search benefit versus verification cost [H/I; NEW].** Compare 1/2/4 candidate programs with executable checks and the same time budget, using only information available at inference. **Return:** gains, regressions, candidate diversity, verification steps, and state-snapshot bytes. **Decision:** whether inference-time search is worth supporting at all.

- [ ] **D016 — Fixed-point resolution horizon [I; NEW].** Feed controlled repeated small updates and alternating-sign updates into each recurrent cell, then confirm findings on natural conversations. **Return:** lost updates, drift, saturation, and recovery after reset for several formats. **Decision:** whether error carry, slower decay, or wider state is justified.

- [ ] **D018 — Train-time versus test-time compute [H/I; NEW].** Compare longer training of a smaller model, shorter training of a larger model, and bounded inference search. Use separate fixed-training-budget and fixed-answer-latency comparisons. **Return:** quality/cost tradeoffs. **Decision:** whether more Mac experimentation can permanently reduce calculator work.

- [ ] **D019 — Real user request distribution [H; NEW].** Assemble a separate collection of tasks the owner actually wants to do, covering ordinary, awkward, and unsupported requests. Annotate acceptable answers and tolerable delays before scoring. **Return:** task frequencies and weighted utility alongside unweighted category scores. **Decision:** direct the next ideas toward actual usefulness without hiding rare catastrophic failures.

- [ ] **T001 — Precision allocation.** Compare current packed INT4 with row/group 4/8-bit and 2/4/8-bit allocations under the same sector budget. Start with a small set of sensitive matrices rather than an exhaustive assignment search. Return quality, metadata bytes, decoding work, and installed sectors. **Ideas:** I001.

- [ ] **T003 — Exceptions and scales.** Separately sweep high-precision exception budgets of 0/0.1/0.5/1% of weights and group sizes 16/32/64/128; then test the best pair with scale compression. Count indices, exponent tables, and random accesses. **Ideas:** I004, I010.

- [ ] **T006 — Random-access lossless blocks.** Try independently compressed 256-byte/1-KiB/4-KiB tiles with a raw-block escape. Return worst-case encoded size, index bytes, cold/warm decode cost, and whole-turn time. Reject streams requiring full preceding-matrix decompression. **Ideas:** I009.

- [ ] **T007 — Deep/narrow screen.** Explore widths 96/128/160/192 with 4/6/8 layers, rejecting shapes that cannot fit before training. Use a fixed raw-text budget. Return task quality, parameter bytes, and calibrated kernel-based costs. **Ideas:** I011.

- [ ] **T008 — Shallow/wide counter-control.** Explore 2/3/4 layers at widths 192/256/320 only when their complete bundles fit. Match cost against T007 finalists. Return whether fewer layer transitions repay larger matrix work. **Ideas:** I012.

- [ ] **T009 — Resolve the shape winner.** Retrain the best deep/narrow and shallow/wide arms with three seeds and comparable optimization budgets, then time complete integer implementations. Return uncertainty and quality/latency tradeoffs rather than a single-seed winner. **Ideas:** I011, I012.

- [ ] **T019 — Experts by layer.** Compare four experts everywhere with 1/2/4 allocations across depth, constrained by equal sectors. Return accuracy and whether savings should be reinvested in another layer. **Ideas:** I023.

- [ ] **T025 — Vocabulary and domain weights.** Compare 256/512/1,024/2,048-piece tokenizers with ordinary and calculator-weighted training text, shortlisting with D017 before retraining. Return raw-text coverage, neural steps, full tokenizer/head size, and answer time. **Ideas:** I031, I035.

- [ ] **T027 — Boundary and rare-name handling.** Test digit-safe merge rules and a byte-escape path separately, then together. Return round-trip correctness on names/expressions and latency for rare strings, including tokens crossing parser boundaries. **Ideas:** I036, I039.

- [ ] **T035 — Student-prefix correction.** Compare ordinary teacher forcing with on-policy teacher corrections at matched training cost. Separate immediate wrong-action errors from accumulated-prefix errors. Return fresh free-running task success. **Ideas:** I053.

- [ ] **T036 — Teacher/source diversity.** Compare one teacher with task-selected specialists; separately test difficulty filtering and multiple valid solution programs. Control accepted data volume. Return semantic accuracy, training cost, and regressions; combine only individually useful changes. **Ideas:** I054, I119, I120.

- [ ] **T038 — Post-rounding action margin.** Compare several bounded margin strengths against ordinary loss under identical precision. Return correct-action margins, confidence calibration, and complete answers after export. **Ideas:** I056.

- [ ] **T039 — Quantization schedule.** Compare exact format from initialization, staged bit reduction, and delayed state quantization. Allocate the same substantial final-format training phase. Return seed variation and integer quality, not the best pre-quantization checkpoint. **Ideas:** I060.

- [ ] **T040 — Action and length weighting.** Separately sweep operand/operator loss weights and output-step penalties. Return task completion, omitted units/assumptions, answer length, and task latency. **Ideas:** I055, I057.

- [ ] **T041 — Outcome preference learning.** Compare CE-only, simple pairwise loss, and DPO using verified correct/incorrect short-program pairs. Include empty-answer and ambiguous-question controls. Return reward exploits and fresh-task gains. **Ideas:** I058.

- [ ] **T042 — Disposable auxiliary heads.** Train role/unit/intent auxiliaries separately and in a small combined arm; remove them at export. Return the deployed model's quality and confirm that no unwanted parameters or operations remain. **Ideas:** I059.

- [ ] **T046 — Typed and nonlinear conversions.** Test dimension checking and explicit affine/reciprocal conversions against generated reference cases, including negative temperatures, compound units, and incompatible dimensions. Return exact results or declared approximation/error behavior. **Ideas:** I061, I062.

- [ ] **T047 — Rational arithmetic.** Compare naive bounded fractions, cross-cancellation, and selective wider fallback. Include cases where intermediates overflow but the simplified result fits. Return exactness, code size, peak stack, and worst-case execution. **Ideas:** I063.

- [ ] **T048 — Decimal fixed point.** Compare decimal mantissa/exponent arithmetic, binary fixed point, and supported OS arithmetic where available. Return rounding, range, error, conversion cost, and full temporary-memory use. **Ideas:** I064.

- [ ] **T049 — Small systems and roots.** Implement and test bounded matrix solving and bracketed roots separately. Include singular systems, intermediate growth, discontinuities, and missing brackets. Return failure behavior and cost at the maximum allowed input size. **Ideas:** I065, I066.

- [ ] **T050 — Approximate functions and probabilities.** Compare table/polynomial/CORDIC choices for the required functions; separately test cancellation-based combinatorics and fixed-point probability routines. Return maximum error by domain, underflow/overflow behavior, code, and timing. **Ideas:** I067, I068.

- [ ] **T051 — Intervals and stoichiometry.** Independently test bounded uncertainty propagation and chemical balancing against checked references. Include interval singularities and unbalanceable inputs. Return usefulness versus installed bytes and worst-case computation. **Ideas:** I069, I070.

- [ ] **T059 — Explicit finish head.** Compare ordinary end-token prediction with a trained finish decision for complete semantic answers. Return premature stops, redundant continuations, and useful-answer latency. **Ideas:** I079.

- [ ] **T060 — Domain-aware repeat handling.** Compare no intervention, generic repetition penalties, and prose-only stop/repair rules. Include repeated digits, terms, and valid repeated actions. Return harmful suppression as well as prevented loops. **Ideas:** I080.

- [ ] **T061 — KV bits and key width.** Independently sweep 8/4/2-bit KV formats and 8/16/32/64-dimensional keys, then test selected pairs. Include scales and recent high-precision regions. Return copy accuracy, RAM, unpack cost, and full attention time. **Ideas:** I081, I085.

- [ ] **T063 — Position and sparse retrieval.** Test integer relative-position bias and hard/few-position attention independently. Return ordered-copy accuracy, repeated-digit errors, table bytes, and score/retrieval cost. **Ideas:** I084, I086.

- [ ] **T070 — Actual sector allocation.** Compare layouts selected by byte size alone with sector-aware layouts, including all tables and metadata. Test installation in a disposable emulator state. Return occupied sectors, allocation failures, and stable model mappings. **Ideas:** I101.

- [ ] **T074 — Table footprint crossover.** Compare small interpolated tables, direct flash tables, and larger RAM-resident tables for each used nonlinearity. Return approximation error, full-model quality, and cycles including interpolation. **Ideas:** I108.

- [ ] **T076 — Dictionary/index/cache.** Compare direct compressed definitions, sparse lexical retrieval, and template-normalized semantic cache. Include unknown queries and operand rebinding. Return false hits, coverage, total bytes, and answer time. **Ideas:** I121, I122, I123.

- [ ] **T077 — Small non-generative controller.** Compare prototype classifiers, shallow trees, and bounded finite-state distillation on a declared task domain. Return held-out wording accuracy, abstention, worst-case branches, and state/table explosion. **Ideas:** I124, I125, I126.


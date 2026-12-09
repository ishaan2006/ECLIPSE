# FFN Observatory: implementation architecture for TIG1

Status: design only. No profiler, model modifications, server, or UI have been implemented by this document. All commands, filenames, APIs, and interfaces below are proposed unless explicitly described as existing. The companion SVG contains invented example counts, not measurements.

## 1. Purpose and boundaries

Build a local developer tool that answers: Which FFN hidden neurons participate in inference? How frequently, for which tokens, at what magnitude, and under which routing, sparsity, and quantization conditions? Save reproducible statistics and optional token-level traces; explore them in a 3D bar plot whose horizontal plane represents one FFN bank and whose vertical axis is activation count.

Initial target: the existing Stage 3 PyTorch model, inference only, on CPU and MPS. The tool runs on the developer's host. Stage 2 and integer-reference adapters follow after Stage 3 correctness. Emulator/device telemetry is a separate future project. Never label host model statistics as calculator measurements.

Ordinary collection must not modify model mathematics. Ordinary observation does not retrain weights. Explicit research experiment commands may generate data, preview edits, or orchestrate training as specified below; never prune neurons automatically or infer a neuron's semantic purpose from its activation count. The separately configured ablation mode in section 12.6 temporarily intervenes on activations. An inactive neuron on one dataset is not proven universally dead. The tool observes numerical behavior, not biological firing.

Deliver the foundation in two usable releases: (1) exact offline collection, persistence, and inspection; (2) interactive local viewer and optional live updates. Then implement all eight investigation features in section 12 using the ordered extension plan in section 13. These extensions are part of the intended final scope. Logging must work with no browser or server running.

## 2. Repository findings that determine the design

Inspected source anchors:

- `train/stage3_model.py`: `Stage3LanguageModel.mlps` contains one `SequenceRoutedExpertMLP` per layer. Resolve actual shapes from the loaded configuration; defaults are not checkpoint facts.
- `SequenceRoutedExpertMLP.forward`: top-1 routing selects one expert per token. An expert selected anywhere in the batch is evaluated on the entire `[B,T,D]` tensor, then multiplied by its gate. Counting every computed row would incorrectly count unrouted tokens.
- `_apply_relu2_and_topk`: ReLU squared, optional hard top-k, then optional rounding/clamping to `[0,255]/64`. A selected top-k slot may equal zero. With `top_k <= 0` or `top_k >= width`, this implementation does not apply a mask.
- Shared anchors are a separate bank, executed for all tokens. Their width is `shared_anchor_units`; routed expert width is `hidden_size - shared_anchor_units`. Anchor k is `max(1, top_k * shared_anchor_units // hidden_size)`.
- `ExpertMLP` is a different older module: ReLU squared divided by 64, stable argsort, fixed maximum 32 slots, and different fake quantization. It requires its own adapter.
- `reference/integer_llama_reference.py` and `reference/stage2_ternary_llama_reference.py`: Stage 2 hidden FFN values are the signed gated product `(silu_q16(gate) * up) >> 16` before `w2`. A positive-only activity test is wrong here.
- `reference/stage3_integer_ops.py::relu_squared_expert` currently squares signed accumulator values without first applying ReLU, and quantizes before top-k. These operations are not interchangeable with the sequence model. Record actual adapter semantics; do not silently repair or claim equivalence. Investigate parity in a separate change.
- `train/run_e038_localization.py::load_models` is an example of config/checkpoint loading, not a library API to import wholesale. It also loads a teacher and has experiment-specific paths. Create an independent loader accepting explicit paths.
- Existing dependencies include PyTorch, NumPy, PyArrow, pytest, and matplotlib. No existing web application is assumed.

## 3. Measurement contract (implement this before a UI)

### Identity

A neuron is one intermediate hidden channel entering a bank's down projection. It is not a residual output dimension and not an individual weight.

Canonical identity: `(model_fingerprint, layer_index, bank_kind, expert_index, neuron_index)`.

`bank_kind` is `routed`, `anchor`, or `dense`; expert index is null outside routed banks. Use a serialized bank ID such as `layer:2/routed:1`, `layer:2/anchor`, or `layer:2/dense`. Include a topology list in every run. Neuron indices are zero-based, immutable, and local to their bank.

### One observation

One opportunity is one selected valid token-position row at a layer, under a declared observation scope. Exclude padding using an explicit boolean validity mask; never infer validity from token ID because EOS can also serve as padding. Input data supplies sample ID, sequence length, token IDs, and optional group label. Batch context supplies validity and observation masks of shape `[B,T]`.

Define `v = validity_mask & observation_mask`; `r = selected_expert == bank_expert` for routed banks and true otherwise. Eligibility is `v & r`. Count every `v` row once in layer opportunities, even if a bank is skipped. Count eligible rows in bank opportunities.

For eligible row t and neuron j, let a[t,j] be the actual hidden value passed into the down projection, after sparsity and quantization. Default activity is `isfinite(a) & (abs(a) > epsilon)`, with epsilon 0. For quantized tensors record code scale and zero point; zero means mathematical zero, not necessarily integer code 0. For the current Stage 3 sequence model the codes are unsigned and zero point is 0.

`activation_count[j] = sum(eligible[t] & active[t,j])`

`conditional_rate[j] = activation_count[j] / bank_opportunities`

`global_rate[j] = activation_count[j] / layer_opportunities`

A zero denominator returns null, displayed as “not observed,” never as 0%. An unvisited expert has zero opportunities, unlike an expert observed repeatedly with zero outputs. For example, 20 activations out of 40 routed opportunities and 100 layer opportunities means 50% conditional and 20% global activity.

Also record:

| Field | Exact meaning |
|---|---|
| selected_count | Actual top-k mask selected this slot, including selected zeros; null if selection is not captured |
| pre_mask_nonzero_count | Nonzero transformed activation before masking |
| masked_nonzero_count | Nonzero after masking before quantization |
| quantization_zero_count | Masked value was nonzero but final value became zero |
| saturation_count | Pre-clamp quantized code lies outside representable bounds; equality to a bound alone is not proof of clipping |
| boundary_count | Final code equals a representable bound; separate from saturation |
| positive_count / negative_count / zero_count | Signs of finite final values across eligible observations |
| nonfinite_count | NaN or infinity; disjoint from finite statistics |
| mean, M2, min, max, sum_abs, sum_squares | Final finite values including zeros; mean and M2 use mergeable Welford statistics |
| active_sum, active_abs_sum | Values and magnitudes restricted to active observations |
| first_active, last_active | Logical observation ordinal, null until active |

Maintain `finite_count` explicitly. Mean excludes nonfinite observations but rates use all opportunities and report nonfinite count alongside them. Fail the collection by default on nonfinite values; an explicit diagnostic mode may continue and flag the run.

Optional diagnostics: per-bank router distribution and entropy, top-1 versus runner-up router margin, per-token number of active units, activation-magnitude histograms with fixed recorded bin edges, and bounded strongest-token examples. Do not call the softmax router score a calibrated confidence.

A weight-aware optional score is `abs(a_j) * norm(W_down[:,j])`. Label it “isolated contribution magnitude”; it ignores cancellation, residuals, biases, and downstream nonlinearities and is not causal importance. Causal ablations belong to the separate, explicitly configured experiment mode in section 12.6; ordinary collection remains observational.

### Token scope and repeats

MVP uses teacher-forced corpus evaluation: each supplied token position is counted once per sample. Overlapping windows require dataset-level ownership masks so a source token is counted only in its owning window, or an explicit `window_occurrences` scope.

Generation has separate scopes: `execution` counts every valid recomputed row; `new_positions` counts prompt rows once then only newly appended rows in later forwards. Full-prefix inference must not silently count the prompt repeatedly in the second mode. The final sampled token has no activation until fed into a forward pass. Store prompt/decode phase and token-position origin. Never combine scope types into the same aggregate partition. Cached generation support requires its own adapter tests.

Training mode is deferred: dropout, moving weights, backward recomputation, and gradient checkpointing change the interpretation. Reject a training-mode session in MVP; later support must explicitly distinguish forward invocations and optimizer steps.

## 4. Components and data flow

```mermaid
flowchart LR
  I[Checkpoint + config + tokenized corpus] --> R[Offline runner]
  R --> M[Existing model forward]
  C[Validity and observation context] --> O[Observation session]
  M --> A[Model-specific adapter taps]
  A --> O
  O --> S[Bounded batch reducers]
  S --> W[Single durable writer]
  W --> D[(Manifest + SQLite + Parquet)]
  D --> Q[Read-only local API]
  Q --> U[3D viewer + 2D heatmap + table]
  D --> E[CSV / JSON / offline report]
```

The observation session is a context manager with deterministic cleanup. It owns adapter registration, observation context, bounded counters, and flushing. It must not own or alter model weights. Disabled mode creates no telemetry tensors. Enabled mode detaches values before reductions; never store tensors retaining an autograd graph.

Proposed internal contracts:

```python
SessionConfig(epsilon, scope, strict=True, trace_policy, flush_batches=100)
BatchContext(sample_ids, token_ids, valid_mask, observe_mask,
             original_positions, phase, group_id, batch_ordinal)
BankObservation(bank_id, final_hidden, eligible_mask,
                selection_mask=None, pre_mask=None,
                pre_quant=None, pre_clamp_codes=None)
observer.begin_batch(context)
observer.record_routing(layer_id, expert_indices, router_logits)
observer.record_bank(observation)
observer.end_batch()  # validate, reduce, commit a complete batch
```

`final_hidden` has shape `[B,T,H_bank]` or a documented flattened equivalent. Optional stage arrays have the same shape. Eligibility is never derived from nonzero output. Each layer/bank expected for a batch is either recorded once or explicitly marked skipped with zero eligible opportunities. Reject duplicate/missing emissions. Null optional metrics mean unavailable, not zero.

### Recommended instrumentation

Add an optional observer callback to the two Stage 3 FFN classes, guarded by a single `if observer is not None`. Preserve signatures and outputs for existing callers. Factor intermediate computation only enough to expose the existing tensors and masks; do not execute top-k a second time. Capture its actual indices because tied `torch.topk` membership need not match a reconstructed mask.

In sequence FFN forward:

1. Emit router choice once per layer using the existing `expert_idx`.
2. For expert i that is computed, capture the pre-mask transform, actual mask, pre-quant tensor, and final hidden from the existing computation.
3. Emit bank observation with eligibility `context.v & (expert_idx == i)`.
4. Preserve the existing `down` call and straight-through gate exactly.
5. For an uncomputed expert, emit skipped metadata without allocating a synthetic activation tensor.
6. Observe anchors with eligibility `context.v`, using their own mask and quantization stages.
7. Return the identical residual result.

A down-projection pre-hook can support a limited final-value prototype, paired with captured router choices. It cannot accurately recover all mask/quantization diagnostics. Prefer explicit optional taps for the full implementation. Do not monkey-patch forward or rerun FFNs solely to observe them.

Adapters declare `adapter_id`, version, supported model type, topology, stage semantics, and metric capabilities. Unknown models fail with an actionable error instead of guessing layer names. Use context-local session state or explicitly passed session objects, not a global singleton.

## 5. Persistence and exact replay

Proposed run directory: `build/ffn_observatory/<run_uuid>/` (ignored generated output).

```
manifest.json
stats.sqlite
trace/part-000001.parquet     # optional
exports/                    # requested exports only
```

Manifest schema version 1 includes UUID, start/end timestamps, running/completed/failed/aborted status, result label `[host]` or `[host-int]`, git revision and dirty-state flag, hashes of checkpoint/config/tokenizer/corpus, resolved config, topology, adapter semantics, device and dtype, dependency versions, seeds, epsilon, scope, quantization metadata, trace policy, metric capabilities, and counts of processed, committed, omitted, and failed batches. Hash file contents, not only paths. Distinguish QAT host floats from true host integer execution.

SQLite is the authoritative aggregate store, with a single writer and read-only readers. Tables:

- `runs(run_id PRIMARY KEY, schema_version, status, last_committed_batch, metadata_json)`.
- `banks(run_id, bank_id, layer_index, kind, expert_index, width, PRIMARY KEY(run_id,bank_id))`.
- `partitions(run_id, partition_id, scope, phase, group_label, PRIMARY KEY(...))`; start with one partition, permit a bounded set of dataset groups. “All” is a derived merge, not a second ingestion path.
- `layer_stats(run_id,partition_id,layer_index,opportunities, PRIMARY KEY(...))`.
- `neuron_stats(run_id,partition_id,bank_id,neuron_index,opportunities,finite_count,activation_count,selected_count,... mean,M2,min,max,... PRIMARY KEY(...))` containing the fields in section 3.
- `committed_batches(run_id,batch_ordinal,observation_count, PRIMARY KEY(...))`.
- `trace_shards(run_id,shard_id,relative_path,row_count,sha256,status, PRIMARY KEY(...))`.

Use signed 64-bit counters with overflow checks. SQLite REAL stores float64 statistics. Merge Welford states using counts, means, and M2; never average batch means without weighting. Aggregate integer raw-code checks can use exact integer sums where bounds permit; decoded float statistics do not establish bit-exact execution parity.

Each flush transaction merges complete batch deltas and inserts their committed-batch keys atomically. Duplicate batch keys must not increment counters again. Keep pending batches bounded. On crash, only committed batches are durable. Restart as a new run linked by `parent_run_id` in MVP; exact resume requires restoring input cursor, model/recurrent state and RNG state and is deferred. Never claim transparent exact resume based only on counters.

Trace rows: `run_id, batch_ordinal, sample_id, original_position, phase, layer, bank_id, neuron_index, final_value, active, selected?, token_id?`. Default trace is OFF. Support explicit modes: selected neurons, selected samples, or seeded sampled observations. Apply a trace policy before materializing rows. Keep exact aggregate counting independent of trace sampling. Sparse active-only traces cannot reconstruct inactive opportunities; preserve batch/eligibility metadata if replayable trace is promised. Disable arbitrary re-thresholding from aggregates: a different epsilon requires full eligible values or a new run.

Write Parquet shards to temporary names, close and checksum, atomically rename, then register in SQLite. Crash before registration leaves an orphan shard to quarantine or delete, never silently include. Trace durability must not be presented as atomic with aggregate transactions. Record trace completeness separately.

Disk full or writer failure: strict mode stops with an incomplete run and visible error. Optional best-effort live mode can discard trace only, record its lost-row count, and preserve aggregates. Never silently drop aggregate observations. Backpressure blocks the producer at a bounded queue limit.

Raw text is not logged by default. Token IDs and even activation traces may reveal input information; enable trace deliberately. Token display is an opt-in join to the original corpus. Never collect credentials or unrelated files into manifests. Keep server bound to loopback; validate run IDs against the run registry, not arbitrary client paths.

## 6. 3D visualization specification

See `FFN_OBSERVATORY_3D.svg` for an illustrative drawing.

Default: one selected layer and bank; each bar is exactly one neuron. For bank width H, choose `cols = ceil(sqrt(H))` and `rows = ceil(H/cols)`. Map neuron j to `(x=j%cols, y=floor(j/cols))`. Leave unused cells blank. This is an index layout, not a learned spatial relationship or physical neural anatomy.

Vertical z is exact activation count by default. Offer conditional/global rate and mean absolute magnitude as explicitly labeled alternatives. Linear height is default. Logarithmic mode uses `log1p(count)` for geometry but retains raw counts in hover and labels the axis transform. Do not use a smooth surface, which invents values between neurons.

Display a baseline marker for zero-count neurons so they remain selectable. Unobserved neurons use a separate gray treatment. Height is count; optional color is conditional rate with fixed 0–100% scale. Show bank opportunities, layer opportunities, scope, epsilon, run identity, and observation coverage next to the chart.

Controls: run selector; layer selector; routed expert/anchor selector; phase/group selector; height metric; color metric; linear/log toggle; reset camera; pause live refresh; export. Orbit, zoom, pan, hover, and click-select are required. A selected neuron opens counts, denominators, magnitude statistics, mask/quantization diagnostics, and available token examples. The detail panel must say when tracing was disabled or sampled.

An alternate overview uses x=neuron index, y=layer or expert bank, z=count, with unequal widths shown as missing cells. It is not the default single-FFN plane. Never overlap anchors with routed units or connect bars with fictional synapses.

Provide a synchronized 2D heatmap and sortable keyboard-accessible table with the same data, selection, and filters. Missing WebGL must still allow useful inspection. Color cannot be the only way to distinguish values. Side-by-side run comparison requires matching topology and semantics; otherwise show a mismatch and disable direct neuron deltas. Normalize comparisons by opportunities and label dataset differences.

Proposed UI stack: small TypeScript/Vite application using Three.js instanced boxes for bars, ordinary DOM controls and table, and a Python FastAPI read-only API. These are proposed dependencies: verify current official documentation and pin compatible versions at implementation time. No cloud service or production hosting is needed. Offline HTML report generation can follow; do not make it a prerequisite for the viewer.

Proposed HTTP endpoints:

- `GET /api/v1/runs`: registry metadata and completion state.
- `GET /api/v1/runs/{id}/topology`: valid layer/bank IDs and capabilities.
- `GET /api/v1/runs/{id}/banks/{bank}/stats?partition=...`: neuron records and denominators from one consistent database snapshot.
- `GET /api/v1/runs/{id}/neurons/{bank}/{j}/examples?limit=20`: bounded available trace examples.
- `GET /api/v1/runs/{id}/progress`: committed batch watermark and status.

Return 404 for unknown IDs, 400 for invalid filters, and structured errors. Return integer counts as decimal strings in JSON to avoid JavaScript precision loss beyond 2^53; convert only visualization geometry to float. Paginate tables/traces. Start with polling progress once per second; fetch stats only when watermark changes. Future streaming should send snapshot version notifications, not one browser event per activation.

## 7. Resource and performance policy

Never store `[dataset_tokens,layers,experts,hidden]` by default. Reduce a batch into O(total neurons) counters. Avoid Python loops per token/neuron; use vectorized reductions. A loop over banks is acceptable. Baseline correctness path: detach eligible bank values, transfer bounded chunks to CPU, then reduce using NumPy float64/int64. This can synchronize MPS; measure and disclose overhead. Later optimize reductions on-device only with supported dtypes and equivalence tests. Do not assume float64 or all integer reductions work identically on MPS.

Illustrative estimate: 6 layers × 4 experts × 256 channels = 6,144 routed neurons without anchors. At approximately 160 bytes of numeric accumulator state per neuron, basic state is about 0.94 MiB, excluding database/Python overhead and optional histograms. Raw float32 values for 1 million tokens × 6 layers × 256 selected expert channels are about 6.14 GB decimal before IDs or compression; storing all four computed experts is about four times that. These are arithmetic estimates, not measured TIG1 results.

Defaults: aggregate-only; bounded input batch; 100-batch or 5-second flush, whichever happens first; one writer; live viewer at most one refresh/second; token example cap 20 per explicitly selected neuron; no all-pairs neuron correlation. Histograms and traces are opt-in with run-level byte limits. Document that global exact top-token examples require examining all eligible rows, while sampled examples are not global maxima.

Performance acceptance is evidence-based: benchmark identical inputs with profiler disabled, aggregate-only, diagnostic stages enabled, and tracing enabled. Warm up, synchronize accelerator timing boundaries, record tokens/sec, wall time, peak memory, and disk bytes. Do not invent a slowdown guarantee. Target aggregate overhead under 20% as an initial goal, not a correctness gate or measured claim; report actual results and optimize if needed.

## 8. Files to create during future implementation

```
tools/ffn_observatory/
  __init__.py
  __main__.py       # collect, inspect, export, serve
  config.py         # validated options and manifest types
  identity.py       # topology and fingerprints
  context.py        # valid/observation masks and positions
  session.py        # lifecycle and complete-batch validation
  adapters/
    base.py
    stage3_sequence.py
    stage3_legacy.py
    stage2_integer.py
  aggregate.py      # exact counters, moments, merge
  storage.py        # migrations, transactions, durable shards
  runner.py         # explicit checkpoint/config/corpus loading
  api.py            # read-only local queries
  export.py
  viewer/           # package manifest, TypeScript, styles, tests
 tests/test_ffn_observatory_*.py
```

Only `train/stage3_model.py` initially needs production model instrumentation. Later integer adapter work may add optional callbacks to reference files. Keep optional server packages lazy-imported so model training and ordinary tests do not depend on web packages. Add separate profiler/viewer dependency manifests, not an unreviewed upgrade of the existing requirements file.

## 9. Ordered build plan with completion gates

1. **Contract and fixtures.** Implement topology, masks, option validation, scope and metric types. Add a hand-computable fixture with two experts, four neurons, padding, zeros, negatives, and selected-zero slots. Gate: exact expected counts and denominators from handwritten values.
2. **Reducer.** Implement counters, Welford merge, finite handling, diagnostics, and overflow detection. Gate: vectorized output matches a simple test oracle; arbitrary batch splitting and merging give identical integer counts and numerically equivalent float statistics.
3. **Stage 3 taps.** Add disabled-by-default observer interfaces and capture actual masks without changing top-k. Gate: exact logits, model state, and RNG state equality for instrumentation on/off on CPU; test MPS when available and record skipped coverage. Existing callers remain compatible.
4. **Routing correctness.** Test a batch where each expert is selected by some tokens but evaluated on all rows. Gate: each expert denominator includes only its routed valid tokens; sum of routed opportunities equals layer opportunities. Test anchors, absent anchors, all-zero activations, zero/unbounded k, and tied top-k values.
5. **Storage.** Implement schema, batch transactions, manifests, and bounded shards. Gate: reload matches in-memory state; repeated batch IDs do not double count; injected writer failure leaves a readable incomplete run; orphan shards excluded.
6. **Offline CLI.** Load explicit user-supplied checkpoint/config and tokenized corpus; validate architecture and strict state-dict compatibility. Do not auto-select a “best” checkpoint. Gate: small corpus produces inspectable saved results; padding and observation masks work; config/hash/label fields complete.
7. **Trace and exports.** Add bounded selective traces and CSV export. Gate: trace limits respected; aggregate counts unchanged by trace policy; examples and manifests correctly disclose sampling and omitted data.
8. **Viewer API and UI.** Build deterministic mock data first, then connect persisted runs. Gate: every bar maps to one neuron; hover count matches SQLite; zero/unobserved states differ; camera works; heatmap/table and exports agree; browser unavailable does not block collection.
9. **Live read mode.** Poll committed watermark; use consistent snapshots. Gate: no partially merged frames; closing the viewer does not affect the run; writer progress and failures are visible.
10. **Secondary adapters.** Implement legacy and Stage 2 separately, with their own capability metadata and golden numerical cases. Gate: integer outputs remain byte-exact before/after observation; negative gated values count correctly; incompatible semantics cannot be silently combined.
11. **Documentation and validation.** Write quickstart, schema reference, privacy/storage explanation, and measured overhead report. Run targeted tests and `make -C tests fast`; follow repo merge rules if merging. Do not run training, emulator experiments, or alter existing task state merely to build this tool.

Do not skip directly to the chart: a good-looking chart over incorrect routing counts is a failed implementation.

## 10. Intended user workflow

The commands below describe the future interface; they do not exist yet. Run from TIG1 with `PYTHONPATH=$PWD` and the repository venv. Replace example paths with actual files.

```sh
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory collect \
  --adapter stage3-sequence \
  --config train/configs/stage3_final.json \
  --checkpoint build/S3-T19b/student_best.pt \
  --input build/my_tokenized_eval.jsonl \
  --device cpu --scope corpus_positions --epsilon 0 \
  --trace off --output build/ffn_observatory/my-run

PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory inspect \
  --run build/ffn_observatory/my-run --layer 2 --bank routed:1

PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory serve \
  --runs-root build/ffn_observatory --host 127.0.0.1 --port 8765

PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory export \
  --run build/ffn_observatory/my-run --format csv \
  --output build/ffn_observatory/my-run/exports/neurons.csv
```

Input JSONL contract: one record with unique `sample_id`, nonempty `token_ids` list, optional `group`, optional original source positions and ownership mask. Reject duplicate IDs, out-of-vocabulary IDs, invalid masks, or unsupported lengths. Enforce model max length; do not silently truncate. Batch padding is runner-managed. Tokenizer hash is required when IDs come from a tokenizer; otherwise declare externally supplied token IDs with vocabulary provenance.

On collection start print resolved topology, label, scope, epsilon, trace policy, and output path. Refuse to overwrite an existing run. On completion print actual valid observations, committed batches, duration, path, and any missing capabilities. On interruption flush completed pending batches when possible, mark aborted, and retain a readable run.

In the browser: open the run, choose layer 2/expert 1, inspect the 3D plane, click a tall bar, compare its global and conditional rates, inspect quantization loss, then export. To find low-use neurons, sort the table by conditional rate while checking opportunities. To compare corpora, collect separate runs with identical weights and semantic settings and compare normalized rates. Any candidate pruning decision requires controlled evaluation; the separate ablation subsystem in section 12.6 supplies initial intervention evidence but does not automatically prune weights.

## 11. Acceptance checklist for the implementing agent

- [ ] Counts mean post-mask/post-quantization nonzero values under an explicit epsilon.
- [ ] Routing eligibility, layer denominator, bank denominator, padding, and repeats are correct.
- [ ] Selected-but-zero, unrouted, and unobserved states remain distinct.
- [ ] Anchor topology and signed Stage 2 activations are handled without conflation.
- [ ] Observing does not change numerical model behavior, weights, RNG, or return types.
- [ ] Aggregates persist exactly across save/load; trace limitations are disclosed.
- [ ] Storage is bounded, failures visible, schema versioned, and run provenance recorded.
- [ ] 3D height is count by default; the plane is explicitly an index layout of one FFN bank.
- [ ] A usable 2D/table fallback and accurate exported values exist.
- [ ] Existing host tests pass and measured profiler overhead is documented.
- [ ] No host results are described as emulator/device measurements.


## 12. Required investigation features

All eight features below are required for the complete tool. They extend the foundation without weakening its measurement, provenance, or bounded-memory rules. A feature requiring unavailable telemetry must show its exact capture requirements and offer a proposed recollection configuration; never fabricate details from aggregate counters.

### 12.1 Token-by-token playback

**User flow:** select a captured sample, choose its layer/bank, then use previous/next, a position slider, or timed playback. Highlight the input token associated with the forward observation. Keep the predicted next token separate: position t activations produce logits predicting position t+1 in ordinary causal evaluation. Show expert choice, actual mask membership, final activation value, and available intermediate stages.

Provide two chart modes: instantaneous magnitude for the selected observation, and cumulative activation count through that observation. Label the z-axis when switching; instantaneous magnitude is not a count. Signed values use bars above/below zero. A timeline lists logical input position, forward invocation, phase, and original source position. Full-prefix execution can contain multiple observations of one token; do not collapse them without an explicit scope selection.

**Capture:** introduce `playback` trace mode for explicitly selected samples and banks. Save every eligible hidden channel for these samples, including zeros, rather than only active values. Save per-layer routing, validity/observation masks, and invocation metadata even when the currently selected bank is not routed. An unrouted bank displays “not routed,” not a zero activation vector. An unrecorded bank displays “not captured.” Stage capture is optional and capability-labelled. Impose sample, token, and byte caps before collection starts; record precisely which ranges were captured.

**Implementation:** `playback.py` reads bounded token frames from indexed trace shards. Cache at most a configured number of frames in the browser; cancel stale requests when scrubbing. Compute cumulative counts from complete captured frames only, using prefix blocks or lazy accumulation. Never present cumulative sampled frames as full-run totals. Add `GET /api/v1/runs/{id}/samples` and `GET /api/v1/runs/{id}/samples/{sample}/frames?bank=...&invocation=...&start=...&limit=...`.

**Gate:** a three-token fixture produces the expected instantaneous values and cumulative counts; zero, unrouted, and missing frames are visibly distinct; keyboard controls and scrubbing work; next-token labels have no off-by-one error.

### 12.2 Prompt comparison

**User flow:** choose two captured samples and inspect synchronized charts, routing differences, and a delta table. Support the same checkpoint on different prompts first. Label which side is baseline. Allow manual position pairs, matching absolute positions, and deterministic token-sequence alignment. Show insertions/deletions as unmatched, never zero-valued activations.

**Alignment:** token-ID alignment requires matching tokenizer fingerprints. Use a documented deterministic longest-common-subsequence alignment with a stable tie rule for repeated tokens. Set a maximum alignment length and require manual alignment above it rather than allocating an unbounded quadratic matrix. If tokenizers differ, disable automatic token alignment; allow explicit user-selected spans and label these as span comparisons. Text alignment, if later added, must not imply equivalence of token positions.

**Comparison:** show final-value deltas only where both banks were eligible and captured. Where expert routing differs, show a routing-change badge and per-side values rather than inventing a paired expert activation. Compare aggregate conditional/global rates alongside their separate denominators. Raw counts may be shown but are not normalized comparisons. Require compatible adapter semantics, epsilon, stage, and scope for direct metric deltas. A correctness label must come from a saved evaluator result or explicit annotation; the viewer cannot decide that an answer is correct from its wording.

**Implementation:** `comparison.py` creates an immutable comparison specification containing source run/sample IDs, alignment mode, explicit aligned pairs, metric, and compatibility report. API: `GET /api/v1/comparisons/prompt?...` for bounded comparisons; saved comparison specifications live in investigation bundles. The API stays read-only.

**Gate:** compare a prompt with an inserted token and repeated tokens; verify alignment is deterministic, missing positions are not zeros, tokenizer mismatch disables automatic alignment, and routing changes do not become misleading numeric deltas.

### 12.3 Activation pipeline inspector

**User flow:** click a neuron at a captured token to open a stage-by-stage table and compact flow diagram. For Stage 3 sequence experts show up-projection output → ReLU² → actual top-k selection → masked value → rounded code before clamp → clamped code → decoded down-projection input. Show epsilon, scale, limits, and mask decision next to the values. Anchors and legacy adapters use their actual equations and stage order.

**Capture:** extend selected-neuron diagnostic trace with `stage_id`, raw numeric value, decoded value where applicable, dtype, scale/zero point, actual selected flag, and stage capability. Capture existing intermediate tensors rather than recomputing them. For memory efficiency, capture full-bank final frames for playback only when requested and stage values only for chosen neurons/samples. Rounded pre-clamp code is required to distinguish clipping from merely landing on a bound.

**Interpretation:** identify “zero before mask,” “removed by mask,” “rounded to zero,” “clipped,” and “nonfinite.” Multiple labels may apply, and negative Stage 2 gated products are valid. Do not expose a ReLU stage for an adapter that does not execute it. Down-projection output mixes neurons; label it bank output if displayed, not this neuron's final output.

**Implementation:** add adapter stage descriptors to topology, a `stage_traces` Parquet schema, and `GET /api/v1/runs/{id}/pipeline?observation_id=...&bank=...&neuron=...`. Values absent from capture return unavailable with a reason. The inspector must display recorded values, not a formula-based reconstruction.

**Gate:** fixtures separately exercise selected-zero, masked positive, rounded-to-zero, exact-boundary, clipped, and signed gated-product cases. The inspector identifies each correctly and reports unsupported stages explicitly.

### 12.4 Expert health dashboard

**User flow:** open a run-level overview showing per-layer routing shares, normalized routing entropy, bank opportunities, inactive-observed neurons, saturation, quantization loss, and active-unit distributions. Click any finding to inspect affected banks and its supporting counts.

**Definitions:** for E experts and N routed observations, `p_e = n_e/N`; normalized entropy is `-sum(p_e*log(p_e))/log(E)` for E>1 and N>0, otherwise null. Display the number of experts and N. Neuron inactivity is `activation_count == 0` with positive opportunities; never label unvisited neurons dead. Quantization-loss rate divides quantization-zero count by masked-nonzero count, with null at zero denominator. Saturation rate uses eligible finite pre-clamp observations, which requires its own denominator. Router share is per layer, never across layers with different opportunity counts.

**Rules:** use versioned, configurable thresholds with sufficient-coverage requirements. Proposed starting defaults are informational only: suppress low-use alerts below 1,000 layer observations or below 100 bank observations; flag an expert with routing share below 1%, a neuron with saturation above 5%, and quantization loss above 25%. These are heuristic defaults, not validated TIG1 failure criteria. Display exact rule, threshold, sample coverage, and numerator/denominator. Permit intentional skew, sparse models, and disabled quantization without false errors. A run can be healthy with uneven routing.

**Implementation:** `health.py` derives reports from aggregates and stores rule configuration/version in a report specification. Add a read-only `/health` endpoint. Optional batch-window summaries enable trend plots; cumulative totals alone cannot reconstruct trends. Save window boundaries, opportunities, and non-overlapping deltas if trends are enabled.

**Gate:** synthetic balanced/skewed routing, unvisited experts, low-coverage banks, and disabled quantization produce expected informational findings; every finding links to evidence; no rule turns insufficient coverage into a definitive failure.

### 12.5 Checkpoint comparisons

**User flow:** select two or more profiled checkpoints evaluated on the same corpus specification. Display changes in normalized neuron activity, routing share, mean magnitude, saturation, and quantization loss. Show paired bars or heatmaps, and a checkpoint timeline with explicit checkpoint IDs or recorded optimizer steps.

**Compatibility:** require equal layer/bank/channel topology for index-based neuron comparisons. Matching indices across checkpoints describe the same parameter slot, not a guaranteed preserved semantic concept. Do not compare unrelated independently trained models as semantically aligned neurons. Hard-gate direct deltas on compatible adapter version/semantics, epsilon, observation scope, and quantization units. If quantization changed, permit appropriately decoded-value comparisons only with an explicit capability check; otherwise show side-by-side metrics without deltas. Corpus differences must be prominently labelled; “controlled checkpoint comparison” requires equal corpus/tokenizer/ownership-mask fingerprints.

**Implementation:** `checkpoint_compare.py` accepts an ordered list of run IDs and emits a compatibility report before fetching neuron data. For controlled collection, an orchestration command runs the same immutable corpus/configuration against each explicit checkpoint and records failures independently. Keep batch scheduling and seeds consistent. Do not infer order from file modification times or filenames. Missing checkpoints remain gaps. Report denominator changes, not only rates.

**Gate:** identical checkpoint plus identical inputs yields zero integer-count deltas; topology mismatch blocks direct matching; corpus mismatch removes the controlled-comparison label; missing checkpoint data never interpolates silently.

### 12.6 Controlled neuron and expert ablation

This is a separate experiment subsystem, not a mode accidentally enabled by opening a viewer. It intentionally changes inference activations temporarily while preserving checkpoint files and model parameters. The viewer remains read-only; launch experiments through an explicit CLI specification.

**Intervention contract:** support zeroing selected hidden neurons immediately before their down projection. For routed neurons, affect only tokens actually routed to their expert; for anchors, affect selected valid token positions. Store an explicit intervention position mask, separate from the observation mask. Default intervention scope is all valid positions, even if measurement samples only some positions. Observe baseline and intervention runs separately and label whether a captured tensor is pre- or post-intervention.

For whole-expert ablation, distinguish two operations: `zero_hidden` zeros its hidden vector but may leave a down-projection bias; `zero_branch` suppresses the entire selected expert output after down projection and before residual addition. MVP whole-expert ablation uses `zero_branch`. It does not reroute tokens or remove residual connections. Do not count these two intervention types as equivalent. Shared-anchor branch ablation must be explicitly selected.

**Experiment:** load one explicit checkpoint; run baseline and intervention evaluation with identical data, masks, seeds, and eval mode. Initially use teacher-forced evaluation. Pair losses at matching valid target positions; apply the causal shift correctly and exclude padding. Save baseline loss, intervention loss, delta, evaluated-target count, and optional task evaluator metrics with evaluator version. A loss increase indicates worse performance under this experiment, not universal importance. Report per-sample paired deltas, not only a grand average. Optional uncertainty estimates use sample-level bootstrap with a recorded seed; do not assume correlated tokens are independent samples.

Free-generation comparisons are secondary and must label that sequences diverge after intervention; equal random seeds do not make later token contexts identical. Save decoding settings and both outputs. Do not calculate positionwise activation deltas across diverged generations without an explicit alignment.

**Implementation:** `interventions.py` validates targets and installs a context-managed intervention independent of the observer. `ablation.py` runs baseline/control/intervention phases and writes an experiment manifest linking all run IDs. Always remove callbacks in `finally`, including cancellation and exceptions. Check model state hashes before/after and run a post-cleanup control forward. Never save an ablated checkpoint. Use fresh model instances between conditions where hidden/recurrent state cannot be reliably reset. Reject unsupported compiled/fused paths instead of applying an incomplete intervention.

Proposed command: `python -m tools.ffn_observatory ablate --spec path/to/ablation.json`. Specification includes checkpoint/config/input paths, exact bank/neuron targets, intervention kind, position scope, evaluator and decoding settings, seed, and output directory. CLI validates and prints the resolved intervention before execution; supplying the command authorizes the experiment without another interactive prompt.

**Gate:** ablate a known contributing neuron in a tiny fixture and obtain the handwritten output; ablate a noncontributing neuron and preserve output; prove whole-branch suppression removes bias while hidden suppression does not; verify unrouted tokens remain unaffected at that layer; force an exception and prove callbacks/state cleanup; verify baseline output is restored exactly after cleanup.

### 12.7 Co-activation analysis

**User flow:** choose a single bank, a bounded neuron subset, a scope/partition, and an activity threshold. View an association heatmap and sortable pair table. An optional graph uses thresholded edges and explicitly labels association as noncausal.

**Statistics:** for two neurons measured on the same eligible observations, store `N`, `n_i`, `n_j`, and `n_ij`. Show Jaccard `n_ij/(n_i+n_j-n_ij)` and phi `(N*n_ij-n_i*n_j)/sqrt(n_i*(N-n_i)*n_j*(N-n_j))`. Undefined denominators yield null. Show support counts next to coefficients. Raw co-activation count alone is not a normalized association. Do not infer pair counts from individual marginal aggregates.

**Capture/computation:** either collect pair statistics online from eligible boolean activity vectors for the configured subset, or replay complete eligible traces. Seeded sampled traces yield explicitly sampled estimates and sample denominators. Default maximum subset is 256 neurons (65,536 matrix entries); reject larger requests unless an explicit higher memory budget is provided. Accumulate with integer-safe operations; avoid narrow integer matrix multiplication overflow. Persist selected identities, epsilon, scope, and joint coverage. Online pairing must not require raw token text retention.

Cross-bank analysis is deferred until joint eligibility and observation joins are explicitly implemented. In particular, different top-1 experts in the same layer cannot both be routed for one token; a mechanically empty intersection is not evidence of meaningful negative association. MVP rejects cross-bank requests rather than plotting misleading zeros.

**Implementation:** `coactivation.py` owns pair reducers and bounded exports. Save `pair_stats` keyed by run/partition/bank/neuron pair and analysis configuration hash. Add a read-only `/coactivation` endpoint. The UI avoids rendering all edges by default.

**Gate:** handwritten binary vectors give exact pair counts, Jaccard, and phi; constant/never-active vectors return null where appropriate; replay and online counts match; subset limits and incompatible eligibility are enforced; long-run counts do not wrap.

### 12.8 Reproducible investigation bundles

**User flow:** save an investigation with its run references, selected samples/neurons, filters, alignment, comparison specification, health rules, chart metric, camera, and notes. Reopen locally or hand the bundle to another agent. Notes are user-authored annotations, not model measurements.

**Format:** versioned directory or ZIP containing `investigation.json`, `README.md`, checksums, optional exported tables/figures, and optionally selected trace shards. Default is a lightweight reference bundle; portable mode copies the necessary aggregate databases and explicitly selected trace assets. Neither mode includes model weights, raw corpus text, credentials, or unrelated project files by default. A portable investigation supports inspection without a model; rerunning inference still requires separately supplied matching weights/config/input files.

Manifest includes bundle schema version, source run UUIDs/fingerprints, relative asset paths, checksums, selected view state, comparison alignment, provenance and capture limitations, and a rerun command/spec template. Distinguish `reopenable`, `portable-inspection`, and `rerunnable-with-external-inputs`. Never imply missing assets are present. Saved filters must reference stable IDs, not table row order or transient UI labels.

**Implementation:** `bundles.py` validates and exports bundles through CLI. Browser “Save investigation” downloads a JSON specification; a CLI command can package referenced data. This preserves the read-only server architecture. Import validates schema, file sizes, checksums, archive paths, and referenced IDs before opening; reject traversal paths, absolute archive paths, and symlinks. Display notes as plain text. Resolve external assets only through explicitly configured local run roots; never execute bundled commands automatically.

Proposed commands: `bundle export --spec investigation.json --output build/investigations/example.zip --portable` and `bundle inspect --input build/investigations/example.zip`. Packaging is a copy operation and must not alter original runs. Record omitted assets and explain any disabled features on reopen.

**Gate:** export/reopen preserves filters, camera, selected neurons, and aligned comparisons; portable mode works without original run paths; missing/corrupt data is reported; malicious paths are rejected; no checkpoint or raw text is included without explicit inclusion configuration.

## 13. Extension implementation order and shared schema additions

Build these after the foundation gates in section 9. The ordering below is the dependency order, not optional scope reduction.

1. **Shared observation index:** add globally unique observation IDs derived from run/batch/forward invocation/sample/position/layer, explicit frame coverage, trace capability metadata, and file indexes. Store sample/observation metadata in SQLite and stage/frame arrays in bounded Parquet shards. Add an adapter stage dictionary. Gate: all frame and stage records join unambiguously; repeated-prefix observations remain distinct.
2. **Playback and pipeline inspector:** implement selected-sample full frames, selected-neuron stages, read APIs, bounded browser caches, and UI modes. Gate: section 12.1 and 12.3 fixtures pass.
3. **Prompt comparison:** implement alignment and compatibility reporting on captured observations. Gate: section 12.2 fixtures pass.
4. **Health dashboard:** implement versioned rules and optional window summaries; use existing exact counters. Gate: section 12.4 fixtures pass.
5. **Checkpoint comparisons:** add controlled multi-checkpoint runner, compatibility checks, and timeline UI. Gate: section 12.5 fixtures pass.
6. **Co-activation:** add bounded pair reducers and heatmap/table; trace replay is available because steps 1–2 are complete. Gate: section 12.7 fixtures pass.
7. **Ablation:** implement isolated intervention runner and numerical tests before exposing its results in the viewer. Gate: section 12.6 fixtures pass, including cleanup after failure. Ordinary collection parity tests must still pass.
8. **Investigation bundles:** integrate all stable view/spec IDs and portable data selection. Gate: section 12.8 round-trip and import validation tests pass.

Add these files under `tools/ffn_observatory/`: `playback.py`, `comparison.py`, `health.py`, `checkpoint_compare.py`, `interventions.py`, `ablation.py`, `coactivation.py`, and `bundles.py`. Extend the viewer with corresponding panels and the CLI with explicit subcommands. Keep module boundaries: read-only query handlers must not start collection, mutate a model, or execute an ablation specification.

Additional persistence contracts:

- `observations`: observation ID, batch and invocation IDs, sample ID, logical/source positions, layer, phase, observation eligibility, selected expert, and capture capability flags.
- `frame_index`: observation/bank identity, shard ID and row group/offset locator, width, captured channel range, complete-frame flag. Partial channel captures never advertise complete-bank playback.
- `stage_descriptors`: adapter/version/stage ID, order, numeric representation, formula description, and quantization metadata.
- `analysis_specs`: immutable schema-versioned comparison, health, and co-activation specifications with content hashes; large pair/window data stored separately and linked.
- `experiments`: ablation specification hash, baseline/intervention/control run IDs, evaluator metadata, completion state, paired result artifact path and checksum.

Use database migrations when extending an already released schema; never silently reinterpret old columns. Readers must tolerate unavailable optional capabilities while rejecting incompatible major schema versions. Every endpoint returns a consistent run watermark and capability summary.

Final feature acceptance requires all eight extension gates, bounded capture/replay memory, documentation of exact versus sampled statistics, and end-to-end inspection of one tiny synthetic run. Real checkpoint performance results must be measured and labelled `[host]` or `[host-int]`; synthetic fixtures must be labelled synthetic. No feature requires a new training run merely to test the tool; the research extensions below use tiny synthetic fixtures for implementation tests and run real training only as an explicitly configured experiment.


## 14. Research workbench: 50 additional required features

This section adds all 50 requested features to the intended final scope, in addition to sections 1–13. IDs R01–R50 correspond exactly to the user's numbered list; ★ preserves the requested early priorities. No experiment is being run by this document. Historical counts and predictions mentioned in research notes are not measurements produced by this tool.

Repository basis: `docs/STAGE3_RESEARCH_PLAN.md` supplies the research sequence and current gates; `docs/E038_edit_plan.md` supplies earlier context. Experiment IDs have been reused: always identify an experiment by specification hash and source-plan revision, not “E039” alone. In particular, `train/run_e039_loop_direction.py` performs a weight-direction experiment while the newer research plan calls constrained decoding E039. Never silently route a command by that ambiguous label.

### A. Where do failures happen?

**R01 ★ Failure browser.** Build a paginated evaluation table with stable row ID, prompt, gold expression, model expression/output, evaluator verdict, split, checkpoint, and decode mode. Show both token and character diffs so a dropped digit inside a multi-character token is visible. Separate expression correctness, numerical-answer correctness, and syntax validity. Read saved final-eval results without rerunning or unlocking the split. **Gate:** known deletion, insertion, and swapped-operator fixtures highlight the exact spans; missing gold is “unscored”; historical cached browsing creates no new evaluation execution.

**R02 ★ Auto failure classifier.** Parse gold and produced expressions using the existing evaluator's grammar. Store multi-label evidence plus one deterministic primary category: syntax first; then operator/direction mismatch; then copy-plus-structure; then copy-only; otherwise unknown/other. Copy-only requires matching operator/AST structure with differing numeric literals; copy-plus-structure covers operand placement/grouping changes without a primary operator substitution. Define direction using operand order and task metadata, not merely token presence. Version these rules and allow audited manual overrides without overwriting machine classification. **Gate:** reviewed fixtures cover every class, overlapping cases, commutative expressions, and unparsable outputs; unknown cases are not forced into a convenient category.

**R03 ★ Per-position labels.** Establish the shared position table before other research views. Each record includes sample, invocation, input position, predicted-target position, gold token, predicted token, correct flag, gold-versus-strongest-alternative margin, prediction top-1/top-2 margin, position class, decode mode, and origin (`model`, `prompt`, `runtime`). Use `<calc>`, digit, operator, `</calc>`, injected, and other classes with versioned lexical rules; a token can cover multiple character classes, recorded as spans. Distinguish teacher-forced correctness from aligned free-generation errors and identify which logits are raw versus constraint-masked. **Gate:** causal shifting, multi-character digits, EOS, padding, inserted runtime tokens, and deleted generated tokens all map correctly; unavailable gold gives null correctness.

**R04 Error curves.** Aggregate error rates by operand digit length, source digit index, output digit index, repeated-digit pattern, category, and mode. Record denominator and confidence interval method; default intervals use resampling of rows rather than treating correlated digits as independent. **Gate:** uneven-length synthetic rows yield handwritten numerators/denominators; empty buckets are null and repeated digits are not double counted.

**R05 Minimal-pair generator.** Create versioned, seeded transformations that change one declared factor: digit insertion/removal, trailing zero, digit substitution, or operator. Regenerate and evaluator-check the gold answer; retain parent row and changed spans. Run on selection/development data only. **Gate:** each accepted pair satisfies exactly its declared transformation; invalid arithmetic, overflow, and unsupported grammar are rejected with reasons; held-out rows cannot seed selection probes.

**R06 Operator confusion matrix.** Align operator occurrences through parsed structure and task direction; include missing, extra, and unparseable categories. Report counts and row-normalized rates separately for expression-level and occurrence-level comparisons. **Gate:** `/`→`*`, operand reversal, multiple operators, and syntax failure fixtures land in documented cells without dropping failures from denominators.

**R07 Paraphrase sweep.** Use 5–10 versioned approved paraphrase templates per task while preserving operands, intended operation, and gold result. Store wording-arm IDs and score each arm with paired row identities. Do not use evaluator agreement alone as proof that wording preserves meaning; templates must encode known semantics. **Gate:** semantic templates and substitutions pass a reviewed fixture set, reproducible seeds reproduce text, and no final-eval examples become generated development data.

**R08 Training-coverage lookup.** Index the exact training snapshot by template ID, category, operator, operand order, digit lengths, and normalized prompt/expression fingerprints. Return exact matches and broader bucket counts separately, with dataset hash and normalization version. Coverage is evidence of exposure, not proof that a failure is or is not caused by a data gap. **Gate:** known exact/template/bucket matches return correct counts; unavailable training data produces “coverage unknown,” never zero.

**R09 Split leak checker.** Check training, the declared 133-row selection split, and the declared 150-row final split for exact token/text duplicates, normalized-expression overlap, and near-duplicate template/operand families. Differentiate exact leakage from expected shared templates. Record creation provenance: a selection subset deliberately extracted from a corpus must be excluded from the actual training snapshot being claimed clean. Final-split checking uses a privileged local split service, returning overlap findings without exposing its prompts to search tools. **Gate:** seeded leaks at every normalization level are detected; the checker verifies actual checkpoint-training manifests and never claims historical nonexposure solely from today's files.

### B. Which component causes it?

**R10 ★ Direct logit attribution.** Capture additive residual increments for embeddings, layer embeddings, attention, minGRU, routed FFNs, and anchors, plus the final head and copy boost. For a fixed gold/wrong pair, reconstruct the final residual as a sum, apply the final RMSNorm scale computed from that actual residual to each contribution, then project through the effective head weights. For the class-factored head, report class-logit and within-class-token terms separately (same-class differences cancel the class term). Include head biases and quantization/rounding residuals as explicit remainder terms when exact additivity does not hold; never silently distribute them among components. The fixed-normalizer decomposition describes attribution at this forward pass, not causal effects. **Gate:** component terms plus bias/remainder reconstruct the observed raw logit margin within a declared numerical tolerance, including QAT and copy boost; large remainders are visible and unsupported architectures fail closed.

**R11 Logit lens.** Apply the declared final normalization/head to residual snapshots at each layer, showing gold rank, margin, and predicted token. Mark this as an untrained diagnostic lens; exclude the final copy boost by default or label an explicitly reconstructed boost separately. **Gate:** the last snapshot reproduces pre-copy final logits under the same head path, and early-layer values are not described as actual model predictions.

**R12 ★ Activation patching.** On explicitly aligned donor/recipient observations, replace one component output in the recipient with the saved donor tensor, then rerun all dependent downstream computation. Record clean/corrupt baselines, patch location, alignment, value shape, metric, and recovery. Use same-model compatible states initially. Interventions on recurrent state must recompute later time steps; patching only a returned output is a different intervention. **Gate:** identity patches preserve output, a synthetic causal patch changes the expected margin, invalid alignment is rejected, and context cleanup restores baseline.

**R13 Head-level patching.** Expose a head axis only when the adapter has real heads. The inspected `SequenceCausalAttentionLayer` has one attention map and no multi-head reshape; advertise one head, not fabricated subheads. Capture a real head's pre-output-projection contribution and patch it before the shared projection. **Gate:** a single-head adapter exposes exactly one selectable head; a synthetic multi-head adapter changes only the selected head and recomputes downstream output correctly.

**R14 ★ Attention view.** Capture actual post-mask attention probabilities for selected rows/layers/heads. Show causal source positions and a pointer-hit rate against a task-derived matching-source-position set. Repeated digits may have multiple eligible sources; derive expected sources from operand alignment rather than treating every equal digit as correct. Report attention argmax ties using a documented rule, plus attention mass on all valid sources. **Gate:** future positions have zero probability, repeated-digit fixtures use correct source sets, and low attention is not presented as proof of low causal importance.

**R15 Attention knockout.** Set one declared source score to negative infinity before softmax and recompute normalization and downstream output. Specify layer/head/query/source positions. Refuse an intervention that masks every permissible source unless an explicit zero-output policy is selected and labelled. **Gate:** surviving weights renormalize, excluded weight is zero, identity/no-op controls hold, and all-masked cases never silently create NaNs.

**R16 Copy operator inspector.** Show actual `copy_gate`, cumulative `context_presence`, and per-token boost. For the inspected model this boost is `sigmoid(copy_gate(h)) * 1.5 * context_presence`; bind the displayed multiplier to adapter metadata rather than assuming every checkpoint uses it. Presence is binary cumulative presence, not a token occurrence count. **Gate:** repeated digits do not multiply presence-based boost; disabled copy operators display unavailable, and the reconstructed boost matches the observed logit delta.

**R17 minGRU state inspector.** Capture gate, candidate, state before/after quantization, state norm, and per-dimension drift across selected digit spans. Preserve recurrence order and identify resets/context boundaries. Offer bounded dimension selection and norm summaries, not unrestricted whole-corpus state dumps. **Gate:** a handwritten recurrence matches all displayed states/drifts; same digit at different positions is not collapsed; no “counting signal” conclusion is automatic.

**R18 Linear probes with control task.** Fit simple probes for source-digit index or digits remaining using development representations. Split by source/template family to prevent near-duplicate leakage. Use held-out probe data, matched-capacity shuffled-label controls, fixed regularization search on probe-development data, and learning curves. Store probe dataset hashes, feature site, seeds, and label derivation. **Gate:** random-label controls fail on held-out examples while a synthetic encoded signal is recovered; final eval is never used for probe fitting or tuning.

**R19 Direction finder.** Package difference-of-means directions, split-half cosine stability, concentration statistics, and logit checks into a versioned command. Define concentration as top-k squared-coordinate energy divided by total squared norm and record k; use independent halves with stratified labels. Record normalization and direction orientation. **Gate:** synthetic known directions are recovered, zero-norm directions are rejected, and direction extraction/test sets are disjoint.

**R20 Steering sweep.** Add a saved direction at explicit residual sites/positions over a predeclared scale grid, with alpha=0 control and norm-relative scale reporting. Route through the intervention runner, hypothesis gate, and selection-only evaluation. **Gate:** zero scale reproduces baseline, only requested sites change, scales are reproducible, and selection/gate metadata accompanies every result.

**R21 Input saliency.** Run a separate gradient-enabled analysis of a declared target margin with respect to input embeddings; compute gradient×embedding and show signed contributions per token. Disable ordinary inference-mode wrappers for this command without updating weights. Mark QAT straight-through gradients as surrogate derivatives and nondifferentiable integer execution as unsupported. **Gate:** a differentiable toy model matches analytical gradients, gradients are cleared after execution, and integer adapters cannot emit fake saliency.

**R22 Router on errors.** Join router choice, top-two router margin, and optional entropy to R03 labels. Compare right/wrong positions while stratifying category, digit position, layer, and mode; show coverage and counts. **Gate:** joins respect predicted-target offsets, padding and runtime-origin tokens are handled explicitly, and reported differences do not imply router causation.

**R23 Teacher versus student divergence.** Compute per-position `KL(P_teacher || P_student)` from full raw logits using stable log-softmax on matching token contexts/vocabularies. Refuse direct KL for incompatible tokenizers without an explicit mapping. For representations, use centered linear CKA on matched observations to allow different widths; declare layer mapping rather than assuming equal depth. **Gate:** identical models yield approximately zero KL and unit nondegenerate self-similarity; incompatible contexts and constant representations are flagged, not scored misleadingly.

**R24 Margin calibration.** On selection/development rows, evaluate raw margin as an error detector using reliability bins, AUROC/precision-recall where defined, and coverage-versus-error curves. Fit any calibration or threshold on separate development folds, grouping by row/template. Report logits are not probabilities. **Gate:** an independent held-out development fold measures detection quality, one-class datasets yield undefined metrics where appropriate, and no retry threshold is selected on the final eval.

### C. Can it be fixed without training?

**R25 ★ Constrained decoding simulator.** Implement the newer research plan's E039 as a host simulator: number tokens inside `<calc>` must follow prefixes of typed prompt numbers or a versioned permitted-constant set, while the rest of the grammar follows the declared evaluator grammar. Use token-aware transitions; a token may contain multiple characters. Support negative signs, brackets, decimals only where grammar permits, and constants that prefix longer prompt numbers. Empty allowed sets trigger the specified unconstrained fallback with exact reason, position, candidate set, and fallback outcome logged. Compare against the same-mode incumbent on selection rows and report R46 b/c. **Gate:** prefix collisions, invalid continuations, negative numbers, and forced fallback pass deterministic fixtures; no use of gold expressions in decoding; effectiveness gate is measured, not presumed.

**R26 ★ Oracle-copy ceiling.** Define a diagnostic oracle that substitutes gold numeric-literal digits at declared expression positions while allowing operators/structure to remain model-driven. Record precisely how missing/excess digit spans are aligned and whether delimiters are forced; report stricter token-aligned and span-replacement variants separately if both are offered. Gold is allowed only because this is explicitly an oracle, not deployable inference. Report actual end-to-end accuracy and remaining failure classes; the historical 130/150 estimate is not a measured result or universal upper bound. **Gate:** identity oracle leaves already-correct literals intact, operator errors remain possible, and final-split oracle execution passes the locked-evaluation protocol rather than bypassing it.

**R27 Decode-mode axis.** Make no injection, shipped runtime injection, and counterfactual `strip929` separate explicit runner modes. Preserve the exact source implementation/version, token-ID mapping, original versus injected positions, and origin of every token. Do not assume ID 929 has the same semantics for other tokenizers. **Gate:** training/runtime fixtures reproduce all three streams; injected tokens are not counted as model-predicted correct digits; metrics cannot merge modes by default.

**R28 Inference knob sweep.** Run predeclared grids over supported knobs such as activation top-k, copy-boost scale, and sampling temperature on selection rows only. Distinguish activation top-k from decoding top-k; temperature has no effect on deterministic greedy argmax unless other operations change. Save baseline, grid, seed replicates, timings, and winner-selection rule. **Gate:** unchanged knobs reproduce baseline, unsupported knobs reject explicitly, and candidate ranking cannot read final-split metrics.

**R29 Weight-edit preview.** In memory, quantize a proposed delta into INT8 codes using each layer's actual frozen shift and rounding convention. Report changed-code fraction, clipping count, decoded delta norm, cosine alignment, and retained projection along the requested direction; zero requested direction gives null ratios. **Gate:** boundary and half-rounding fixtures match the actual quantizer exactly, frozen shifts remain unchanged, and preview never writes back to the source checkpoint.

**R30 Edit sweep runner.** Evaluate a grid of R29-derived edits in isolated model instances with immutable incumbent and candidate hashes. Automatically apply the paired selection gate; evaluate expensive old/story/final checks only at the declared final-candidate stage. Missing required checks mean pending, not pass. Store multiple-search provenance: a selection p-value after searching a grid is not fresh confirmatory evidence. **Gate:** failed/pending candidates are never marked accepted, source weights are unchanged, and selecting a winner cannot trigger repeated final-eval access.

**R31 Retry rule simulator.** Freeze a threshold learned via R24, then simulate unconstrained decoding followed by constrained retry only when the declared per-position or per-row margin rule fires. Specify whether retry restarts the full answer or resumes a prefix. Record trigger rate, corrected/broken pairs, fallbacks, extra generated tokens, and runtime cost. **Gate:** never/always-trigger controls match baseline/constrained behavior under the same restart policy; thresholds cannot be retuned on final results.

### D. Training side

**R32 ★ Loss-mask visualizer.** Show the exact collator-produced token IDs, labels, shifted prediction targets, loss weights, ignored positions, and sample boundaries before training. Distinguish ignored tokens from zero-weight labels and show runtime-origin spans where known. **Gate:** displayed weighted loss reconstructs the trainer's loss normalization on a small fixture; EOS, padding, packed samples, and injected-result spans match the actual training path.

**R33 ★ Train/runtime tokenization parity.** Run the real training encoder and runtime injection encoder on the same approved expression fixture and show aligned tokens, text spans, special tokens, source provenance, and loss-mask roles. **Gate:** intentional differences are named and versioned; an unexpected 929-related insertion/removal is flagged; tokenizer mismatch blocks a misleading direct comparison.

**R34 Data mixture explorer.** Compare training/selection/eval category counts, operator distributions, digit lengths, template arms, and effective sampling weights. Distinguish corpus composition from realized sampled batches. Final-split summaries come from approved precomputed metadata, not a new row-content leak into tuning. **Gate:** weighted/unweighted fixtures yield exact totals and unknown categories remain visible.

**R35 Per-token learning curves.** Score an immutable development probe set across explicit checkpoints, retaining token correctness, gold margin, and loss. Show checkpoint steps and token alignment; keep free-generation trajectories separate from fixed teacher-forced curves. **Gate:** stable identities survive reordered batching, missing checkpoints appear as gaps, and the probe set is never silently replaced with final eval.

**R36 Forgetting tracker.** Track per-category accuracy and paired correct→wrong transitions across checkpoints on a fixed development set. Show gained and forgotten examples separately and record denominators. **Gate:** an example that is learned then lost appears in the right transition interval; absent categories are unknown, not perfect or zero accuracy.

**R37 Error-gated loss preview.** Reuse the exact proposed E040 loss implementation to display baseline loss contribution, wrong-argmax mask, extra coefficient, and total weighted contribution per target. Keep the ordinary loss term and define denominators separately for base and gated terms; do not guess from the notation. **Gate:** the sum matches the training function, all-correct batches handle an empty gated subset, and preview performs no optimizer update.

**R38 Verified dream generator.** Use approved programmatic generators/paraphrase lists and `reference/stage3_calc_evaluator.py` to verify answers. Record provenance and reject invalid/overflowing results. Build failure-bucket additions with at least 70% replay by actual sampled row occurrences per training batch (round replay quota upward); also report token fractions. Small batches may therefore be all replay. Preserve a positive sampling floor for mastered buckets; cap curriculum at the research plan's 2–3 accepted rounds. Do not seed generation from held-out failures. **Gate:** every emitted answer passes the evaluator, duplicates/leaks are reported, no batch violates replay quota, and generation alone does not launch training. Optional training/scoring requires an explicit experiment spec and hypothesis.

**R39 Checkpoint interpolation and soup evaluator.** Evaluate predeclared interpolation coefficients and soup weights only for aligned compatible parameter structures from a documented shared training lineage. Specify float interpolation before requantization; use frozen-shift policy and validate nonparameter buffers rather than averaging them blindly. Measure selection accuracy and quantization effects. **Gate:** endpoints reproduce source checkpoints under the declared representation, normalized soup weights and compatible shifts are checked, and source checkpoints are never overwritten.

**R40 Noise floor tool.** Run explicit seed/replicate schedules and paired bootstrap analyses, reporting within-seed repeatability separately from between-seed training variation. Deterministic reruns alone do not estimate training noise. Store sample counts and interval method; use development/selection data and avoid repeated final-eval access. **Gate:** synthetic noisy replicates recover expected variance, identical deterministic repeats report zero observed repeat variance without claiming universal certainty.

### E. Integer path and calculator

**R41 ★ Integer parity diff.** Capture aligned QAT/integer stages with values, units, scales, rounding, masks, router decisions, accumulator widths, and execution origin. Find the first divergence under declared expected equivalence; compare integer codes exactly and decoded floats only under an explicitly justified tolerance. Surface the current `relu_squared_expert` signed-square and quantize-before-top-k differences as semantic mismatches, not a profiler bug. **Gate:** injected discrepancies localize to the correct earliest stage; unmatched stages show unavailable; never declare global parity from matching final argmax alone.

**R42 QAT versus integer accuracy gap.** Evaluate identical rows/modes through actual supported end-to-end QAT and integer runners, recording per-row paired outcomes and `[host]`/`[host-int]` labels. Primitive integer operators alone are not a complete inference path: block this feature until an end-to-end adapter exists. The research plan's E044 prerequisite is an observed QAT-minus-integer gap of at least three selection rows; preserve signed counts and paired uncertainty. **Gate:** unavailable integer inference blocks the gate, and both paths use the same tokenizer, runtime injection, grammar, and evaluator.

**R43 Accumulator overflow check.** Evaluate operation bounds and actual intermediate sums in sufficiently wide arithmetic, including products, cumulative sums, left shifts, squaring, and requantization. Use Python integers where int64 could overflow. Compare against declared target signed widths and C operation order; distinguish mathematically safe output from unsafe intermediate accumulation. **Gate:** adversarial near-limit fixtures flag the first unsafe intermediate, with operation/source location, without relying on already-wrapped host values.

**R44 Kernel cycle estimate.** Reuse or extend `compiler/estimate_kernel_cycles.py` with explicit dimensions, sparsity, selected kernels, and estimator revision. Report per-kernel and total estimated cycles with assumptions and excluded overheads. Keep estimator results distinct from measured CEmu whole-token timing; no inferred device speed claim. **Gate:** hand-calculated estimator fixtures agree, unsupported kernels are unknown rather than free, and every display/export labels estimates as estimates.

**R45 Size budget view.** Compute actual serialized weight/code/scale bytes per layer plus metadata, alignment, tokenizer, KV/recurrent state, activation scratch, and peak simultaneous buffers. Separate archive storage, RAM, AppVar packaging limits, and resident/transient allocations using a versioned target profile from repository budget docs/build manifests. Do not hardcode a universal TI-84 free-memory number or equate parameter count with RAM. **Gate:** fixture accounting matches packaged byte lengths, peak buffers reflect lifetimes, and missing runtime/toolchain overhead prevents an unconditional “fits” claim.

### F. Rigor and agents

**R46 ★ Paired gate calculator.** Join incumbent/candidate by exact row ID and evaluation settings. Let b=wrong→right and c=right→wrong; use the one-sided exact sign test `P[Binomial(b+c, 0.5) >= b]`, with p=1 when b+c=0. Current selection gate: b−c ≥ 5 and p<0.1. Final no-regression checks: 45-token loss ≤3.858, story loss ≤4.239, syntax ≥0.98. Store thresholds and source-plan revision as configuration; missing checks yield pending/unknown, not acceptance. Report these as protocol gates rather than correction for multiple candidate searches. **Gate:** known binomial cases, zero-discordance cases, mismatched rows/modes, exact thresholds, and missing metrics have deterministic expected results.

**R47 ★ Eval lockout ledger.** Use a shared persistent evaluation broker, not a per-run counter. Register each final candidate by checkpoint-content hash plus config/intervention/decoding/evaluator/protocol hashes and split hash. Freeze the candidate and the full evaluation suite before opening the 150-row split. Atomically reserve one execution lease; write append-only started/completed/failed events. Concurrent duplicates fail; completed requests return cached results. A failed execution consumes the lease by default; a documented recovery may continue only the same frozen job from recorded progress, never a changed candidate. Lockout governs fresh execution/raw-split access; saved authorized results can be browsed repeatedly. This is enforcement within tool-controlled access, not protection against someone independently reading local files. Oracle/diagnostic final-eval arms must be predeclared in the frozen suite or use selection rows instead. **Gate:** concurrent requests execute once, aliases cannot evade content hashes, crashes retain the lease, and every research command uses the broker. No automatic “slightly new” candidate relabeling to inspect the final split again.

**R48 ★ Hypothesis stamping.** Refuse real edit, ablation, patching, steering, or training experiment execution unless a spec-linked `hypothesis.md` exists in the current Git commit and its working-tree bytes match that committed blob. Require a testable prediction, falsifying numeric gate, baseline, split/mode, and planned change. Stamp commit, blob/content hashes, and spec hash in every result. Do not auto-commit a placeholder to bypass this rule. Pure synthetic unit tests are not research runs and use explicit fixture mode that cannot load private datasets/checkpoints. **Gate:** missing/untracked/modified hypotheses block execution; a valid committed hypothesis is accepted; later modifications cannot alter existing result provenance.

**R49 Findings ledger.** Store claim text, author, evidence run IDs, row/metric references, measurement label, scope, hypothesis hash, and status (proposed/supported/refuted/inconclusive/superseded). Validate references and preserve revision history. Mixed-path findings list both labels; estimates and synthetic fixtures are labelled separately. Generate a proposed progress-summary fragment but do not silently rewrite `STAGE3_PROGRESS.md` with unsupported claims. **Gate:** dangling evidence is rejected, changed conclusions retain their prior version, and measured claims cannot be backed solely by estimated or synthetic evidence.

**R50 ★ `explain` command for agents.** Provide `explain --run RUN --row 17 --pos 5 --max-chars 6000` with explicit position convention and stable row-ID resolution. Return bounded structured text/JSON: gold/predicted tokens, raw margin, attribution terms/remainder, attention target and pointer-hit evidence, router state, available patch result, decode origin, and links to source artifacts. Only report captured or previously executed evidence; do not run a patch or open final eval implicitly. Use unavailable fields with capture instructions rather than invented explanations; list omitted fields when truncated. **Gate:** output respects the size bound, every numerical claim resolves to evidence, missing modalities are explicit, and the command performs no model mutation or fresh locked evaluation.

## 15. Research implementation architecture and build order

### Shared data and service boundaries

Add `tools/ffn_observatory/research/` with modules `positions`, `failure_browser`, `classify`, `coverage`, `splits`, `attribution`, `attention`, `recurrent`, `probes`, `directions`, `saliency`, `teacher_student`, `calibration`, `decode`, `sweeps`, `training_data`, `integer_parity`, `budgets`, `gates`, `eval_broker`, `hypotheses`, `findings`, and `explain`. Reuse the existing adapter/session/storage/intervention systems rather than introducing a second tracing framework. Logical modules may be split into files as needed; no production source should import the research UI.

New immutable records:

- `eval_protocol`: hash, split registry IDs, evaluator revision, mode, metric definitions, thresholds, candidate-selection rule, and frozen diagnostic suite.
- `eval_rows`: run/row ID, split hash, gold/output artifact references, verdicts, failure labels/version, and task metadata. Text is explicit evaluation capture, not default ordinary FFN logging.
- `token_positions`: R03 fields, character spans, source/target alignment, observation ID, and raw/masked score provenance.
- `component_traces`: observation/component/stage/head identity, shape/dtype/unit metadata, shard locator, and intervention timing. Enforce configurable trace byte limits for attention O(T²) and residual arrays.
- `candidate_specs`: content hash, parent incumbent, checkpoint and knob/edit/intervention hashes, hypothesis commit/hash, selection result, and gate state.
- `evaluation_ledger`: protocol/candidate/split keys, execution lease, lifecycle events, immutable result checksums, and recovery state. Store in a shared workbench registry outside individual deletable run folders; back it up with the investigation registry.
- `paired_results`: row-aligned outcomes and b/c/p, denominator, no-regression metrics, gate version, and missing-check status.
- `findings`: immutable revisions, evidence references, result labels, and claim scope.

The offline experiment runner performs mutations and expensive inference; the query API/browser stays read-only. CLI generation, editing, training, final evaluation, and intervention commands validate hypothesis/split permissions before opening input files or loading tensors. Read-only summaries cannot accidentally cause a new experiment. Extend capability declarations to residual, attention, recurrent, copy, gradient, integer-stage, and complete-integer-inference support. Unsupported capabilities return an actionable error; no fake multi-head or integer support.

Observation-mode forward parity remains mandatory. Gradient analysis and interventions use separate explicit execution contexts. Preserve model state, RNG policy, and cleanup, and report whether observations are pre- or post-intervention. Source-token origins survive every join; runtime-injected digits never masquerade as learned copying.

### Priority sequence

Preserve the user's preferred early sequence:

`R03 → (R01, R02) → (R46, R47, R48) → (R32, R33) → (R25, R26) → (R10, R14, R12) → R41 → R50`.

Begin with the foundation's identities, exact measurement contract, runner, and storage before this sequence. Establish the split registry and protected-path access at bootstrap so early UI fixtures do not read locked data before R47 exists. Use synthetic or already-authorized saved records for early failure-browser development. R25 and R26 are the first substantive research experiments after governance and tokenization parity; they test the research plan's main bet before calculator code is written. Their success is not assumed.

After the early sequence, complete the remaining features in these dependency groups:

1. Data diagnostics: R09 → R08, R34 → R04, R06 → R05, R07.
2. Component analysis: R11, R13, R15–R17, R22 → R18, R19, R21, R23 → R20, R24.
3. Inference/edit work: R27 before any cross-mode scoring; R28 and R29 → R30; R24 plus R25 → R31.
4. Training diagnostics: R35 → R36; R32 → R37; R09/R34/R46–R48 → R38; R29/R40 → R39. Implement R40 before making significance claims about interpolation/soup gains.
5. Integer/deployment evidence: R41 → R42 and R43 → R44/R45. Actual calculator instrumentation and measured device claims still require a separate authorized implementation and available hardware; these features provide host-side parity and budget analysis.
6. Evidence integration: R49 links every completed group; extend R50 and investigation bundles as each capability becomes available.

These are dependency constraints rather than a requirement to finish all UI polish before useful experiments. The eight investigation extensions in section 12 remain required; unify overlapping machinery (patching with interventions, failure browsing with playback, checkpoint curves with comparisons, evidence exports with bundles) while keeping each feature's gate separately testable.

### Completion criteria

Maintain a feature matrix with R01–R125, implementation state, capability requirements, tests, documentation, and measured experiment status. “Implemented” means its synthetic/integration pass/fail gate passes; it does not mean its research hypothesis succeeded. “Unsupported for this adapter” is an explicit limitation, not full completion of that adapter's promised support. Do not mark a feature complete merely because the UI shell exists.

For every real experiment, record selection outcome, protocol gate status, final-eval lease if applicable, hypothesis hash, measured labels, and links to immutable artifacts. Do not publish historical predictions (including 130/150, expected selection improvements, or estimated cycle wins) as newly measured findings. Documentation changes here authorize planning only, not data generation, training, weight edits, final-eval access, or calculator implementation now.


## 16. Unified research extensions: R51–R125

These 75 features are additional required scope. Their numbering and ★ priorities follow the user-supplied unified-plan feature list. `docs/STAGE3_UNIFIED_PLAN.md` was not present when this section was written. Experiment labels below therefore refer to that supplied list; unresolved algorithm choices must be explicit, versioned experiment specifications, not invented historical facts. Earlier research documents remain evidence only for their own revisions.

The dependencies below refer to existing R01–R50 features and the foundation in sections 1–13. All real experiments retain the hypothesis, split-access, immutable-spec, measurement-label, and cleanup requirements. Tests use synthetic fixtures. None of these additions authorizes an experiment now.

### G. Probe split and overfitting — E039a, E047

**R51 ★ Probe split builder.** Generate a target of approximately 200 evaluator-verified prompts spanning digit lengths 1–6, supported operators, and new approved phrasing arms. Record stratification quotas, seed, provenance, generated/rejected counts, and actual coverage; all cross-product buckets cannot necessarily receive adequate coverage in 200 rows. Use R09's privileged duplicate service against train/selection/final eval without exposing those held-out rows. Freeze a versioned manifest before further selection searches; the original probe remains immutable. **Depends:** R05/R09/R38 and split registry. **Gate:** deterministic generation, verified answers, zero disallowed overlaps, quotas or documented shortfalls, and immutable content hash; never silently pad with duplicates.

**R52 ★ Split access guard.** Enforce split roles before opening data: selection/search commands cannot access the frozen probe; only registered monitors and the explicitly configured E047 audit may score it. Monitors return approved aggregate signals, not examples, gradients, or per-candidate tuning hints. Log every access with principal, purpose, candidate, split hash, and output scope; UI routes and notebook exports must obey the same policy. This governs tool-managed access, not arbitrary user filesystem reads. **Depends:** R47/R51. **Gate:** CLI, API, indirect joins, exports, and retry paths all reject forbidden probe reads; allowed monitor runs produce audited restricted output.

**R53 Wild-probe audit report.** Compare a frozen candidate with the explicit v2 fingerprint on identical probe rows, by failure class × digit length. Flag accuracy decreases of at least 2 percentage points, not two rows; show counts, denominators, paired intervals, and small-bucket uncertainty. Define whether failure class is baseline class or task bucket before scoring so migrations do not change denominators. **Depends:** R02/R46/R51/R52/R116. **Gate:** synthetic −2-point boundary triggers, empty buckets remain unknown, and detailed protected results are visible only to the authorized audit role.

**R54 ★ Overfit monitor.** Plot each experiment's selection change against its restricted probe change with candidate IDs, exposure counts, and fixed incumbent. Predeclare monitor cadence and trip rule; separate a warning from proof of overfitting. Probe feedback itself can influence research, so count disclosures and do not call a repeatedly consulted probe a fresh final test. **Depends:** R46/R52/R56/R118. **Gate:** exact joins across candidates and splits, no row-level probe leakage, missing probe runs remain gaps, and every disclosure increments the monitor-access ledger.

**R55 Bucket taxonomy editor.** Version category × operator × digit-length × phrasing-arm definitions and show counts for permitted splits. Preview changes, ambiguous assignments, and unassigned rows before saving; never mutate old run labels retroactively. Protected-split counts require authorized aggregate access. **Depends:** R03/R34/R52. **Gate:** every row has a documented assignment policy, old reports retain their taxonomy hash, and editing a taxonomy cannot expose protected examples or rewrite historical counts.

**R56 Selection reuse counter.** Count candidate scores, ranking decisions, threshold searches, and human-visible selection summaries on the 133 rows. Report reuse explicitly. Offer illustrative false-positive calculations such as `1-(1-alpha)^m` only under labelled independent-test assumptions, and union bounds as bounds; adaptive correlated searches do not have a reliable universal corrected p-value from count alone. **Depends:** R28/R30/R46/R47. **Gate:** cached redisplays are distinguished from new decisions, all search runners register decisions, and risk displays disclose assumptions rather than claim calibrated adaptive significance.

### H. Constrained decoding — E039

**R57 ★ Allowed-set stepper.** At each `<calc>` step show prompt-number set S, constant set C and their union, parser state, current numeric prefix, allowed token IDs/text, raw top choice, chosen token, and raw/masked scores. Preserve signed/decimal lexical forms under the grammar and distinguish number termination from prefix continuation. **Depends:** R25/R27/R63. **Gate:** recorded transitions reproduce actual choices including multi-character tokens, shared prefixes, termination, and fallback; no allowed set is reconstructed using gold output.

**R58 ★ Fallback browser.** Index every unconstrained fallback with reason, state, allowed set, chosen token, row, and decode mode. Define fallback rate as fallback decisions divided by constrained-decision opportunities; also report affected-row rate separately. Alarm above 5%, with zero opportunities unknown and small-sample coverage visible. **Depends:** R25/R57. **Gate:** exactly 5% does not trigger an “above 5%” alarm, higher rates do, all fallbacks are accounted for, and the denominator excludes unconstrained outside-expression steps.

**R59 Constant set miner.** Recompute C from a declared training snapshot using a versioned literal extractor and user-specified support threshold. Define support as rows containing the constant, alongside occurrence counts; normalize literals only under a documented grammar policy. Diff added/removed constants and downstream allowed sets without auto-installing a new set. **Depends:** R08/R25. **Gate:** fixture support counts and threshold boundaries match; selection/probe/final rows never contribute mining counts; every candidate uses a frozen C hash.

**R60 Class migration view.** Show a Sankey and equivalent table of baseline class → constrained-run class, including correct, unknown, and missing-run outcomes. Use R02's fixed taxonomy version and stable row joins; multilabel classifications use one documented primary category for conservation. **Depends:** R02/R25/R46. **Gate:** incoming/outgoing totals equal paired rows, unchanged and missing rows stay visible, and category relabeling cannot masquerade as accuracy gain.

**R61 Constraint golden-vector exporter.** Export prefix state, token vocabulary mapping, S/C, allowed token IDs, fallback behavior, and expected next state for host-int and C-runtime harnesses. Include schema, grammar, tokenizer, and source-run hashes; use deterministic ordering and exact integer representations. **Depends:** R25/R57/R41. **Gate:** independent consumers reproduce every allowed set and transition; vectors cover negative signs, prefix collisions, invalid state, and fallback; exporting vectors alone is not a claim of C-runtime parity.

**R62 Constrained step cost estimate.** Count actual unique class-head rows, token-head rows, grammar operations, and fallback work per step; shared classes must not be charged repeatedly unless the implementation actually repeats them. Compare to an explicitly modelled baseline, then apply the versioned estimator. **Depends:** R44/R57. **Gate:** hand-counted candidate sets match, unsupported kernel behavior yields unknown, and every saving is labelled estimated until full-model timing confirms it.

### I. Copy mechanism — D1, D2, E041, E041b, E046

**R63 ★ Copy-source aligner.** Parse approved task templates into semantic operand references, mapping expression numeric literals to prompt number occurrences and each literal digit to source character/token spans, number index, and digit index. Represent constants, derived values, absent sources, repeated-number ambiguity, and many-character tokens explicitly. Choose no arbitrary source when parsing cannot establish identity. **Depends:** R03 and evaluator/template metadata. **Gate:** repeated values, shared prefixes, reordered operands, negative numbers, and constants yield correct source sets or explicit ambiguity; mapping never invents a prompt source for a derived literal.

**R64 Pointer-hit curves.** Aggregate R14 attention pointer-hit/mass metrics by actual layer/head × digit index × number length using R63 source sets. Record tie policy, ambiguous-source handling, opportunities, and intervals; distinguish top-one hit from total matching-source mass. **Depends:** R14/R63/R116. **Gate:** bucket totals reconcile with eligible alignments and unavailable head dimensions cannot create fabricated curves.

**R65 ★ Single-digit probe writer (D2.1).** Generate validated prompt pairs differing in one source digit, regenerate gold answers, align token/character spans, and compare observed attention on identical analysis sites. Tokenization may change sequence length, so align explicitly rather than subtract raw matrices. These are development probes, not additions to the frozen R51 probe. **Depends:** R05/R14/R63. **Gate:** exactly one declared digit changes, answers verify, unchanged aligned spans match, and ambiguous/unmatched attention cells are not numeric zeros.

**R66 ★ Weight-only copy-head scorer (D2.2).** Rank real attention heads using explicitly specified OV token-to-self and QK positional heuristics, then compare to measured pointer-hit rankings. Define effective quantized weights and embedding/output directions; exclude nonlinear copy-boost terms from a purported weight-only score. The current sequence attention has one map and no explicit positional embedding/RoPE in that module: report the pure QK positional heuristic unavailable unless an adapter exposes a defensible position representation. Do not infer position-only behavior from arbitrary synthetic vectors. **Depends:** R13/R14/R63. **Gate:** analytic toy attention yields expected scores/ranks, incompatible dimensions fail, and unsupported positional or head capabilities remain visibly unavailable rather than guessed.

**R67 Budget ladder runner.** Evaluate at least three distinct predeclared settings of a supported knob, always including the exact no-op setting. Plot outcome and resource cost with noise intervals; flag adjacent jumps exceeding a configured effect/noise threshold, not an assumed monotonicity law. **Depends:** R28/R40/R46. **Gate:** missing no-op or fewer than three settings rejects the spec; no-op matches baseline; cliff flags record threshold and evidence without declaring jumps invalid.

**R68 Pointer-supervision preview (E041b).** Display target attention mass over R63's eligible source set next to actual attention. Use a specified target distribution (default uniform over equivalent valid sources), masking and normalization, and per-row auxiliary cross-entropy or KL with exact coefficient. **Depends:** R14/R32/R63. **Gate:** target mass sums to one on supervised positions, source-less positions are excluded explicitly, and displayed loss equals the proposed training objective without an optimizer update.

**R69 Shuffled-target control generator.** Produce seeded controls matched in row count, length/bucket distribution, target coverage, and loss weight. Shuffle within declared strata without crossing protected splits; optionally enforce nonidentity permutations where possible and report unavoidable collisions. **Depends:** R18/R68/R52. **Gate:** distributions match requested constraints, no split leakage, deterministic seeds reproduce controls, and accidental correct targets are counted rather than hidden.

**R70 Slot-token rewrite previewer (E041).** Render original/rewrite pairs using `<n1>`/`<n2>` under a versioned operand-slot assignment and runtime resolution grammar. Report actual tokenizer lengths, constants, repeated values, extra mentioned numbers, ambiguous references, and unsupported tasks; allow more slots only via an explicit scheme. **Depends:** R33/R63/R71. **Gate:** resolvable rewrites round-trip to the same expression/value, ambiguous rows are rejected or labelled for review, and savings include all new special-token/injection overhead.

**R71 Tokenizer piece usage stats.** Count training-snapshot piece usage and rank the four least-used eligible BPE pieces. Exclude special/control pieces, required fallback/byte coverage, and reserved IDs; fewer than four eligible candidates is a valid result. Replacement is a preview requiring a new tokenizer fingerprint, encoding checks, and weight compatibility handling. **Depends:** R08/R33. **Gate:** exact fixture counts, excluded IDs never proposed, and no tool edits the current tokenizer in place or assumes low frequency means safe removal.

**R72 Keyed memory simulator (E046).** Simulate an explicitly specified delta-rule memory in host Python with oracle keys, documented update order, initial state, key/value dimensions, normalization, and quantization policy. A default candidate rule may be `M_next=M+eta*(v-M@k)@k.T` for column vectors, but must be recorded as a proposed rule, not inferred E046 fact. Separate retrieve-before-update from retrieve-after-update and label oracle information. **Depends:** R63/R26 and frozen experiment spec. **Gate:** toy associative retrieval and collision cases match handwritten results; oracle use is disclosed; no kernel performance or deployable accuracy claim follows from this diagnostic ceiling.

**R73 Ambiguity flagger.** Detect repeated digits, repeated numeric values, shared prefixes, multiple plausible operand mentions, and source-less constants. Report lexical ambiguity separately from semantic ambiguity resolved by R63. **Depends:** R25/R63. **Gate:** `3`/`351`, repeated equal operands, and distractor numbers receive correct flags without automatically classifying the answer as wrong.

### J. Training objectives — E040a–E040d

**R74 Token weight inspector (E040b).** Show each target's training-only n-gram exposure f, n, normalization, floor, and resulting weight under a versioned objective function. No exact E040b formula is assumed from the feature name; require the formula and clipping/normalization policy in the experiment spec. Slider changes preview weights and loss, not training state. **Depends:** R08/R32/R37. **Gate:** hand-counted exposures and declared formula match, boundary/padding n-grams follow documented rules, and protected data never enters f.

**R75 Bucket weight calculator.** Define baseline bucket distribution p and candidate q, with weights w=q/p on positive-support buckets so `sum(p*w)=1`. Fit an adaptive beta to a declared utility/tilting rule under a specified KL direction and budget; record bounds and zero-support handling. Arithmetic mean of weights need not be one; display the frequency-weighted mean explicitly. **Depends:** R55/R34. **Gate:** weights are finite/nonnegative, probabilities normalize, achieved KL respects budget within tolerance, and zero-budget reproduces baseline without inventing support in empty buckets.

**R76 ★ On-policy rollout viewer (E040c).** Display student-generated tokens, teacher and student scores on those same contexts, per-position reverse KL defined explicitly as `KL(student || teacher)`, and the declared normalized/unnormalized Levenshtein reward. Distinguish exact full-vocabulary KL from sampled log-ratio estimates, which may be negative individually. **Depends:** R03/R23/R27. **Gate:** identical distributions give zero KL, contexts/origins match, reward normalization handles empty expressions, and sampled estimates are not labelled exact token KL.

**R77 On/off-policy mix meter.** Count actual model-sampled versus reference-context target tokens per batch against a declared token-based target lambda. Track padding, runtime injection, and ignored loss tokens separately; report row fractions as a separate metric. **Depends:** R32/R76. **Gate:** realized mixture denominators match the collator/loss definition and short/long sequences cannot silently turn a row-based ratio into a token-based claim.

**R78 Rollout diversity meter.** Count distinct raw expressions and normalized parsed expressions per prompt across declared seeds/temperatures, with and without explicitly configured random-expert sampling. Record validity, number of samples, decoding mode, and router intervention details. **Depends:** R76/R28. **Gate:** duplicates normalize predictably, invalid outputs stay in coverage, and increased randomness is not automatically presented as improved accuracy or unbiased on-policy behavior.

**R79 Optimizer comparison panel (E040d).** Compare configured AdamW, Muon, and M3 implementations with exact package/code revision, hyperparameters, parameter groups, training budgets, loss curves, update norms, shifts, and quantization diagnostics. M3/Muon semantics are not inferred from names; unsupported implementations require an explicit adapter. **Depends:** R35/R40/R80/R48. **Gate:** matched-control fixtures preserve data/initialization, excluded parameter groups are visible, and the panel cannot claim optimizer superiority from unmatched compute or unreplicated runs.

**R80 ★ INT8 clamp tracker.** Track counts at −127 and +127 as requested, while also tracking actual representation endpoints (including −128 where supported) and proven pre-clamp overflow separately. Record per-layer shifts, code histograms, update-induced clipping, and saturation trends. Endpoint occupancy alone is not evidence of clipping. **Depends:** R29/R35. **Gate:** exact-boundary versus out-of-range fixtures differ correctly, denominator is parameter codes, and symmetric/asymmetric endpoint policies cannot be conflated.

**R81 Gradient-alignment scorer (MASS-lite).** Compare candidate-batch gradients to a fixed failing-token development gradient over declared parameter subsets and loss normalization. Use identical model state, no optimizer update, explicit QAT surrogate semantics, and bounded accumulation. **Depends:** R21/R37/R48. **Gate:** known aligned/opposed gradients rank correctly, zero norms yield null, model state remains unchanged, and protected probe/eval failures never supply ranking gradients.

**R82 Bucket gradient conflict matrix.** Compute pairwise cosines of bucket-mean gradients under matched model/loss/parameter subsets and sample budgets. Show gradient norms, row counts, uncertainty, and zero-gradient buckets; normalized cosine alone hides scale. **Depends:** R55/R81. **Gate:** symmetric matrix and expected diagonal hold for nonzero vectors, empty buckets are null, and chunked accumulation agrees with a small exact reference.

### K. Dreaming — E042

**R83 ★ Neighborhood generator.** Extend R38 with evaluator-verified variants of approved development failures: digit changes, length ±1, swapped operands, and phrasing changes. Preserve lineage and transformation type; swaps in noncommutative tasks require recomputed answers. Do not draw seeds from frozen probe/final eval. **Depends:** R05/R38/R63/R52. **Gate:** every accepted answer verifies, transformation constraints hold, leaks reject, and leading-zero/overflow/invalid grammar cases follow explicit policy.

**R84 Dream round ledger.** Store input incumbent, generated/accepted/rejected rows, bucket composition, replay source, realized per-batch replay quota, training settings, gates, and accepted/rejected round status. Reuse R38's at-least-70%-by-row-occurrence rule and also report token fractions. **Depends:** R38/R46/R55. **Gate:** any replay violation fails the round protocol, rejected rounds cannot become incumbents silently, and all counts reconcile to manifests.

**R85 Soft-decay schedule viewer.** Plot configured and realized bucket weights by round, including sampling floor and normalized probabilities. Keep down-weighting distinct from deletion; record why each weight changed. **Depends:** R75/R84. **Gate:** nonempty mastered buckets retain the specified positive floor and displayed realized frequencies are not substituted for configured weights.

**R86 Round stop advisor.** Flag no measurable bucket gain under a declared metric/noise rule and reaching three rounds; count attempted and accepted rounds separately. A default maximum of three accepted rounds follows the earlier plan, with attempted-round budget separately bounded. **Depends:** R40/R84. **Gate:** known plateau triggers, improvement below configured uncertainty is described accurately, and advice cannot silently override an experiment's hard stop.

**R87 Dream trial runner.** Run 50-iteration trials per candidate batch from isolated copies of the same incumbent, under identical replay/budget policy; retain the top 30% by predeclared selection-loss improvement. Specify rounding (default ceil, at least one for a nonempty set), tie-breaking, and failed-trial treatment. **Depends:** R38/R40/R46/R48/R84. **Gate:** initial states match, selected count/rank is reproducible, no trial alters incumbent weights, and all trial selection reads count toward R56.

**R88 Evaluator fuzzer.** Generate seeded grammar-valid/invalid expressions and compare `stage3_calc_evaluator` with an independent bounded big-int/rational oracle implementing the same division, precedence, overflow, and error semantics. Never use unrestricted Python eval. Exact mathematical output and target-domain rejection are separate expectations. **Depends:** evaluator contract and R43. **Gate:** known arithmetic/parser faults are detected, counterexamples shrink and persist, time/depth limits hold, and oracle-unsupported cases are not called parity successes.

### L. Mixtures and soups — E043

**R89 Branch tree view.** Show trunk/parent hashes, branch data recipes, optimizer/seed/budget, evaluation status, and replicate noise bands. Support merges as a DAG instead of forcing soups into single-parent trees. **Depends:** R39/R40/R91. **Gate:** ancestry matches manifests, missing parents are flagged, and branches with incompatible evaluation protocols are not ranked on one unlabeled axis.

**R90 Quadratic mixture fit.** Fit a regularized quadratic response surface over simplex mixture coordinates using archived compatible runs. Record feature basis, regularization, rank/conditioning, cross-validation grouping, and prediction uncertainty; constrain suggested mixtures to the simplex. **Depends:** R40/R91. **Gate:** known synthetic quadratic is recovered with adequate samples, rank-deficient archives report insufficient evidence, and predicted optima remain predictions until measured.

**R91 Recipe archive.** Store immutable mixture vectors, lineage, results, novelty distances, and configurable PUCT inputs. Define distance metric, score scaling, exploration coefficient, prior, and tie-breaking; never mix unlike reward metrics silently. **Depends:** R34/R46/R56. **Gate:** identical recipes deduplicate by content, distances and scores match formulas, and proposals remain selection-only candidates requiring hypothesis/gate checks.

**R92 Branch alignment matrix.** Compute global and per-layer weight cosines in explicitly decoded units for compatible branches, plus shift/buffer compatibility and zero-norm handling. Treat high cosine as a screening heuristic, not proof of a safe soup. **Depends:** R29/R39/R89. **Gate:** identical branches score one where defined, incompatible topology blocks direct comparison, and soup readiness still requires actual evaluation.

**R93 Per-layer learning-rate tier configurator.** Map named layers/parameter groups into declared frequency-based tiers and preview effective learning rates. “Frequency” must be defined in the experiment spec (for example measured usage), including measurement corpus; do not guess a spectral or activation definition. **Depends:** R34/R79/R91. **Gate:** every trainable parameter has exactly one intended group, no duplicate updates occur, and protected-split statistics cannot determine tier settings.

### M. Integer path and runtime — E044, R1'

**R94 Dust cost estimator.** Time warm-up and repeated representative updates on the actual configured path, synchronize timing boundaries, and extrapolate using population, token, iteration, and evaluation costs. Separate measured unit cost from estimated full-run time and include variability. **Depends:** R40/R42 and explicit Dust algorithm spec. **Gate:** timing includes the declared work, units reconcile, startup/evaluation overhead is disclosed, and no unsupported integer-training path yields a fabricated estimate.

**R95 Dust reward trace.** Record perturbation/population identity, per-token rewards, baseline subtraction, variance, and weights under the declared optimizer. If effective sample/population size uses `(sum w)^2/sum(w^2)`, require nonnegative weights; signed raw rewards need a separately justified diagnostic. **Depends:** R94/R03. **Gate:** toy equal weights yield full effective size, degenerate/invalid weights are reported, and raw rewards are not silently exponentiated to manufacture a metric.

**R96 ★ Injection parity diff for training data.** Batch R33 across the actual training corpus and compare tokens, origins, loss masks, delimiters, and runtime-result insertion under each declared mode. Summarize mismatch counts/types and save bounded examples with row provenance. **Depends:** R27/R32/R33. **Gate:** injected 929 mismatch fixtures are found exactly, intentional differences are whitelisted by versioned rule, and row/token mismatch denominators are explicit.

**R97 Decode-mode consistency matrix.** Join per-row outcomes across no-injection, shipped injection, and strip929; show rows correct in only one mode and changes across candidates. Label mode sensitivity as a diagnostic, not automatic reward hacking, and separate model-origin from runtime-origin correctness. **Depends:** R27/R118. **Gate:** all mode combinations have correct counts, missing modes are unknown, and protected row details obey split access policy.

### N. Agent loop — A1–A3

**R98 ★ Experiment DAG view.** Parse `experiments/*/results.md` using an explicit structured metadata block or linked results JSON containing stable node/spec IDs, dependencies, gates, and artifacts. Treat unstructured prose as pending manual mapping; do not infer success from optimistic wording. Refresh derived views automatically without editing source results. **Depends:** R46/R49/R100. **Gate:** cycles, missing prerequisites, and stale evidence are flagged; gate outcomes and blocked-by links match structured records.

**R99 Provenance tag linter.** Extend R48 to require prediction, numeric kill criterion, and provenance tags `[paper]`, `[mine]`, or `[v2]` on factual supporting claims. Require source references for paper/v2 claims and evidence or explicit proposed status for mine claims. Tags do not substitute for truth checks. **Depends:** R48/R109. **Gate:** missing fields/tags block real experiment specs and syntactically tagged but dangling evidence is still flagged.

**R100 Kill-criterion auto-checker.** Evaluate versioned structured predicates against completed metrics using a safe typed expression grammar, not arbitrary code from Markdown. Preserve pass/fail/unknown and distinguish kill, accept, and stop conditions. **Depends:** R46/R48. **Gate:** boundary values, missing metrics, unit mismatch, and nonfinite values behave deterministically; unknown cannot become automatic pass.

**R101 ★ Prediction scoreboard.** Compare committed pre-run point/range/probability predictions to observed outcomes, retaining failed and inconclusive experiments. Calibration charts require probabilistic predictions; point estimates instead show residuals and interval coverage. **Depends:** R48/R49/R100. **Gate:** predictions cannot be edited after results arrive, unsupported calibration metrics remain unavailable, and every observed value resolves to an artifact.

**R102 Jaccard stuck detector.** Tokenize normalized hypothesis text and compare with the previous three using a recorded vocabulary/stopword policy and Jaccard threshold. Report similar passages and structured-spec differences; similarity is a heuristic, not proof that an experiment is redundant. **Depends:** R48/R98. **Gate:** known identical/different fixtures score correctly, empty documents are handled, and warning alone cannot cancel an authorized experiment.

**R103 Strategy arm bandit dashboard.** Show per-arm tries, rewards/wins, uncertainty, priors, and explicitly configured UCB/PUCT formulas. Freeze reward definition and distinguish censored/failed experiments from scientific negative results. **Depends:** R91/R98/R101. **Gate:** hand-computed scores match and changes to reward/scoring version do not rewrite historical decisions silently.

**R104 Four-monitor panel.** Consolidate overfit (R54), mode-sensitive reward-hacking indicators (R97), drift, and stagnation into evidence-linked trip states. Define drift as changes in a declared reference metric/distribution and stagnation as no qualified gain over a specified window; neither has an inferred universal threshold. **Depends:** R54/R97/R100/R101. **Gate:** each trip names baseline, threshold, window, and evidence; missing inputs show unknown, not healthy; monitors respect protected-data output policy.

**R105 Sandbox budget meter.** Track session wall time, experiment counts, and measured resource usage where available. Distinguish elapsed time from CPU/GPU seconds and estimated monetary cost; configure caps and safe stop/checkpoint behavior. **Depends:** runner lifecycle and R98. **Gate:** nested jobs are not double counted, unsupported telemetry is unknown, and exceeding caps stops new work while preserving committed results.

**R106 agent_state dream-pass runner.** Answer a fixed versioned question set from STATE/FACTS and reconcile answers against immutable result artifacts. Classify information as buried, scattered, redundant, or noisy with linked evidence; unresolved answers remain unknown. Produce a proposed memory-cleanup report, not automatic destructive edits or synthetic facts. **Depends:** R49/R98/R109. **Gate:** seeded stale/contradictory facts are caught, every answer has evidence, and no source file is overwritten merely because an agent summarizes it differently.

**R107 Crash signature aggregator.** Normalize exception types and bounded stack locations, strip secrets/unstable addresses, and group failures over a declared recent-run window. At crash rate ≥15%, surface the top three signatures and denominators; distinguish crashes from intentional gate vetoes/cancellations. **Depends:** runner lifecycle/R105. **Gate:** equivalent crashes deduplicate, 15% boundary triggers, no-crash runs remain counted, and raw credentials never appear in signatures.

**R108 Log compressor.** Provide a bounded tail plus counts of repeated lines/signatures, first/last occurrence, exit status, and preserved errors. Retain original logs and byte/line references; compression is a view, not deletion. **Depends:** R107 and runner log index. **Gate:** warnings/errors and completion status survive compression, truncation is explicit, and terminal control sequences/secrets are handled by the log-display policy.

**R109 ★ Claim checker for plan docs.** Extract quantitative claims and classify them as measured, estimated, predicted, threshold, or illustrative. Require measured claims to link to results artifacts with matching units, split, denominator, mode, and label; agent-only assertions are unverified. Support explicit annotations to resolve ambiguous dates/IDs/formulas, rather than treating every numeral as an empirical result. **Depends:** R49/R98. **Gate:** seeded wrong denominator/stale result/unsupported claim is flagged while configured thresholds and clearly labelled examples are not falsely reported as measurements.

**R110 Verification hierarchy runner.** Execute a predeclared ladder: tests → selection → restricted probe monitor/audit → locked final eval → CEmu, stopping on failure or unknown required gates. Prerequisite-specific stages may be unavailable; report blocked rather than success. The hierarchy cannot grant itself probe/final access or treat CEmu as hardware. **Depends:** R46–R48/R52/R100/R111. **Gate:** early veto prevents downstream jobs, final evaluation needs a frozen candidate lease, and reruns return cached protected results when appropriate.

### O. Calculator

**R111 CEmu full-model token timing.** Add a dedicated emulator runner with actual supported full-model inference and captured cycle boundaries per token/layer. Record emulator/toolchain/program/ROM fingerprint metadata without copying proprietary ROMs. Quantify instrumentation overhead or disclose inability to separate it. Label results `[CEmu-standin-rom]`. **Depends:** R41/R61/R110 and a working full-model emulator artifact. **Gate:** layer/token totals reconcile including unattributed overhead, warm-up/state policy is explicit, and absent full-model support blocks measurement rather than substituting kernel estimates.

**R112 Kernel versus in-model comparison.** Join isolated kernel timings to full-model timings for the same code/config/input shapes; show speedups, overhead, and integration differences separately. **Depends:** R44/R111. **Gate:** a toy integration-overhead case exposes disappearing kernel gains, mixed measured/estimated series are labelled, and no isolated win is promoted as an end-to-end result.

**R113 Replay parity (requested as “on-device replay”).** Run identical tokenized prompts/runtime modes through CEmu and host-int, comparing declared output bytes, token IDs, and available intermediate checkpoints exactly. CEmu is emulator replay, not physical-device evidence; a physical runner may later use `[device]` only when real hardware is available. **Depends:** R41/R42/R61/R111. **Gate:** first mismatching byte/token is localized with complete provenance, lengths are checked, and emulator results never acquire a device label.

**R114 Reply latency model.** Estimate per-reply latency from the sum of step-specific token cycles plus setup, injection/evaluator, transfer, and termination overheads. Include slot-token length changes and constrained/fallback costs; specify target clock and measured-versus-estimated inputs. **Depends:** R62/R70/R111. **Gate:** heterogeneous step costs sum correctly, startup is not omitted, and host wall time is not mistaken for target cycle time.

**R115 Flash/archive size diff.** Compare actual packaged artifacts per candidate, accounting for code, model AppVars, tokenizer, metadata, alignment, and target archive allocation. Show RAM separately via R45 and distinguish serialized file sizes from allocated archive/flash footprint. **Depends:** R45/R61/R111 packaging manifests. **Gate:** fixture totals equal artifact accounting, excluded files are disclosed, and missing packaging overhead prevents unconditional fit claims.

### P. Statistics

**R116 Bootstrap confidence intervals.** Provide seeded paired row-level bootstrap intervals for category/bucket accuracy changes and other declared metrics; group resampling by source/template family when dependence requires it. Preserve paired identities and report method, sample size, resamples, and degenerate/empty cases. **Depends:** R46/R55. **Gate:** deterministic seeds reproduce intervals, pairing is retained, and rare/empty buckets yield appropriate limitations rather than spurious certainty.

**R117 Power calculator.** Estimate sample needs under explicit expected gain, discordance rate, significance level, target power, and paired-test policy. The existing b−c ≥5 is an absolute-row gate: state whether it remains five as N changes or is converted to a fixed rate. Use exact enumeration or seeded simulation of discordant outcomes with uncertainty/sensitivity scenarios. **Depends:** R40/R46. **Gate:** zero-effect/zero-discordance/boundary scenarios behave sensibly, achieved power validates on toy simulation, and no unique sample-size promise is made from discordance alone.

**R118 ★ Per-row history ledger.** Record immutable row identity, dataset version, checkpoint/candidate, mode, seed, evaluator version, verdict, margin, and output reference across runs. Keep unscored/absent distinct from wrong; protected-split entries obey broker and viewer roles. **Depends:** R03/R47/R52. **Gate:** reordered input and renamed files cannot break identity, duplicate execution records are distinguished, and unauthorized joins cannot expose protected rows.

**R119 Flip-flop row flagger.** Flag rows whose correctness changes across declared matched seed replicates, showing frequency, sample size, and contributing runs. Report gates both including and excluding them only as sensitivity analysis; the predeclared full-set gate remains authoritative. **Depends:** R40/R46/R118. **Gate:** known unstable rows are detected, missing runs are not treated as flips, and post-hoc exclusions cannot convert a failed primary gate into acceptance.

**R120 Effect size view.** Show paired net gain in rows and percentage points, its interval, discordant b/c counts, and comparable noise-floor evidence. Label denominators and distinguish uncertainty across rows from training-seed variability. **Depends:** R40/R46/R116. **Gate:** arithmetic matches paired outcomes and unlike datasets/replicate noise cannot be combined into an unlabeled universal error bar.

### Q. Workflow

**R121 Run config diff.** Compare resolved configuration, defaults, model/data/tokenizer hashes, code revision, environment, decoding, intervention, quantization, seed, and evaluation protocol. Distinguish semantic changes from path aliases and presentation-only settings; include unknown fields rather than silently ignoring them. **Depends:** manifests/R47. **Gate:** a single meaningful setting change is found despite reordered JSON and identical paths cannot conceal changed contents.

**R122 Bookmark pipeline.** Bookmark permitted development rows, generate R05 minimal pairs, verify answers/leaks, and add them to a versioned exploratory probe pool. Never append adaptively chosen examples to the frozen R51 protected probe or call them held out. A future independent frozen probe version requires fresh generation and a recorded protocol reset; protected source rows cannot seed this workflow. **Depends:** R05/R09/R51/R52/R118. **Gate:** lineage and split roles persist through generation/export, frozen hashes remain unchanged, and a bookmarked final/protected row is refused.

**R123 Reproduce-this-number action.** Attach each displayed metric to run/spec hashes, source artifacts, exact command/working-directory/environment requirements, aggregation query, and expected result. Default to reproducing from saved artifacts; commands requiring protected re-evaluation explain broker restrictions and use cached results. Never embed secrets or execute a command merely by viewing the manifest. **Depends:** R49/R109/R121. **Gate:** a small metric rebuilds from its bundle, missing dependencies are listed, and protected results cannot be rerun through a reproduction bypass.

**R124 Notebook export.** Export a Jupyter notebook and selected permitted data with provenance, deterministic aggregation cells, environment requirements, and clear capture limitations. Default to self-contained analysis of saved artifacts, no auto-executing model/experiment cells or external hidden data fetches. Export only data the requester can access. **Depends:** bundles/R52/R123. **Gate:** clean-kernel execution reproduces the displayed permitted view, notebooks contain no credentials or forbidden split rows, and missing assets are reported explicitly.

**R125 Teacher failure/confidence browser.** Show actual recorded teacher misses and low-margin targets, with checkpoint, split, mode, raw margin definition, and evaluator evidence. “Three misses” is a user-reported historical count to verify, not a hardcoded invariant. Filtering distillation/dream targets uses thresholds chosen on approved training/development data; final-eval misses cannot become training exclusions or generated examples. **Depends:** R01/R23/R24/R38/R52. **Gate:** saved counts reconcile with the selected run, low-confidence flags match the frozen rule, and protected failures remain inspection-only under authorized access.

## 17. Integration, revised priorities, and completion tracking

### Priority changes

The new first-wave work precedes substantive reuse of selection rows. Start from shared identities, observation contracts, split registry, runner/storage, R03 labels, and R46–R48 governance. Implement R63 → R57/R58, and R51/R52 before new research searches. Construct the frozen probe independently before selection-driven refinement; where selection reuse already occurred, record that history rather than pretending this split was available from the beginning.

Then follow the requested waves:

1. **First:** R63, R57, R58, R51, R52. These unlock copy alignment, constrained-decoding inspection, and protected monitoring. R57/R58 require the R25 simulator; develop against synthetic fixtures before scoring.
2. **Next:** R65, R66, R118, R54. R66 may legitimately expose unsupported positional scoring for the current architecture; do not invent heads to satisfy a UI checklist.
3. **Then:** R76, R80, R83, R96 for on-policy objectives, quantization health, dreaming neighborhoods, and injection parity.
4. **Ongoing:** R98, R101, R109 for experiment status, prediction tracking, and claim evidence.

Retain the earlier early sequence R03 → R01/R02 → R46–R48 → R32/R33 → R25/R26 → R10/R14/R12 → R41 → R50, inserting the first-wave probe guard before any real selection sweep and copy-source alignment before pointer analyses. Dependency prerequisites can be implemented as thin tested services before polished dashboards. This order does not remove any feature from R01–R125 or the eight original extensions.

### Shared implementation additions

Extend `research/` with logical modules `probe_splits`, `access_policy`, `monitors`, `taxonomy`, `copy_alignment`, `constraint_trace`, `pointer_targets`, `rollouts`, `gradient_analysis`, `dream_rounds`, `recipes`, `optimizer_metrics`, `agent_loop`, `emulator`, `statistics`, and `reproduce`. Reuse existing registry, traces, intervention runner, bundles, and evaluator rather than duplicating implementations per experiment.

Add versioned records:

- `split_versions` and `split_access_events`: role, hash, creation provenance, permitted consumers, exposure/disclosure count, and query-output policy.
- `source_alignments`: semantic operand/source identities, character/token spans, ambiguity sets, and alignment version.
- `constraint_steps`: S/C fingerprints, parser/prefix states, allowed-token set, chosen/raw-top tokens, fallback reason, and cost inputs.
- `bucket_taxonomies` and `recipe_versions`: definitions, weights, mixtures, normalization, KL policy, and lineage.
- `row_history`: stable identities, verdicts, modes, seeds, evaluator versions, margins, and artifact links.
- `training_windows`: actual replay/on-policy fractions, optimizer update/clamp summaries, shifts, and objective version.
- `experiment_nodes`, `prediction_records`, and `monitor_events`: structured dependencies, immutable predictions, gate outcomes, trips, and evidence references.
- `timing_and_size_artifacts`: label, binary/build fingerprints, cycle boundaries, unattributed overhead, measured/estimated status, and target profile.
- `reproduction_specs`: source metric/query, commands, environment, checksums, authorized export scope, and missing prerequisites.

Enforce protected access in the shared data service, including derived queries, row histories, bookmarks, notebooks, explain output, and bundles. Requesting an export cannot expand data permissions. Monitoring may reveal aggregate signals only under its frozen policy; detailed audits are separate authorized consumers. A single run's deleted folder must not erase evaluation leases or split exposures.

### Research versus tool acceptance

Track every R01–R125 feature with implementation status, dependency IDs, adapter capabilities, synthetic/integration test result, docs, and separately measured research outcomes. Count R51–R125 as 75 distinct features, not as completed because a predecessor exposes similar fields. Reuse implementation where appropriate while testing the new contracts independently.

All requested pass/fail gates apply to implementation correctness. Scientific gates can fail on real data without making a correctly implemented tool defective. Unsupported hardware/adapter capabilities remain explicit blocked scope. Physical-device replay requires hardware; emulator replay is useful but is not a substitute for a device claim. New feature support must not weaken existing exact aggregate accounting, numerical observation parity, data provenance, or cleanup.

No runtime, weights, datasets, experiment state, or evaluation access is changed by this architecture update. The document and drawing remain planning artifacts only.

## 18. Explicit state model and recovery requirements

This section closes cross-feature lifecycle contracts. It is a required implementation gate for every foundation, investigation, and research feature. It enumerates known state classes rather than claiming that arbitrary future implementations have no possible additional states. New asynchronous operations, caches, data representations, or side effects must extend this register before shipping.

### Common rules

Every persisted entity has a stable ID, schema version, owner, revision, and creation/update time. State transitions use validated commands with expected revision and idempotency key; illegal transitions fail explicitly. Use monotonic durations for budgets and UTC timestamps for provenance. Event records and materialized summaries must reconcile after restart. Timestamps alone do not establish ordering or completion.

Separate these dimensions rather than packing them into one status: execution state, data completeness, verification outcome, access permission, scientific gate outcome, and environment capability. A completed process can have partial traces or fail a scientific gate. A tested feature can require unavailable hardware. A successful HTTP request can contain an unknown metric.

### State register

| Entity | Required states / distinctions | Transitions, recovery, and acceptance evidence |
|---|---|---|
| Run | planned, validating, ready, running, stopping, completed, failed, aborted, interrupted | Validate before loading protected inputs. Terminal completion requires all required writes/metrics closed. Abrupt process death becomes interrupted on reconciliation; do not infer completion from an output file. Test termination before/during/after flush. |
| Input | absent, unreadable, invalid, valid, changed-after-validation, exhausted | Bind opened content to its fingerprint; reject mutations or snapshot input. Empty inputs produce explicit zero-coverage results or validation failure according to command contract. Test missing, empty, truncated, and changed inputs. |
| Model | unloaded, loading, ready-eval, ready-gradient-analysis, intervened, dirty, failed, released | Validate config/state compatibility before ready. Concurrent sessions cannot mutate one instance. Dirty/failed cleanup requires reload or proven restoration. Test partial load and exception recovery. |
| Observation batch | begun, collecting, validated, queued, committed, rejected | Exactly one valid emission per expected layer/bank or explicit skip. Partial batches never increment durable aggregates. Duplicate identities must match payload checksum or fail as conflicts. Test retries with identical and differing payloads. |
| Observation eligibility | valid-observed, padding, scope-excluded, unrouted, skipped-computation | Store reason/capability separately from numerical value. Excluded rows cannot become zero-value samples. Test all reasons in one fixture. |
| Numeric value | finite-zero, finite-active, finite-below-epsilon, NaN, positive/negative infinity, unavailable | Preserve sign and threshold semantics. Strict nonfinite failures retain readable incomplete provenance. Export cannot turn null/NaN into zero. Test serialization and UI round trips. |
| Trace coverage | disabled, complete, subset-of-channels, subset-of-positions, sampled, truncated-by-budget, lost-after-error, corrupt | Coverage metadata identifies exact observed ranges and policy. Requested analyses require appropriate joint coverage; reject impossible reconstruction. Test a complete aggregate with incomplete traces. |
| Writer/shard | buffered, temporary, closed, checksummed, renamed, registered, orphaned, missing, corrupt | Only registered verified shards are queryable. Reconcile rename/register crash windows. Aggregate and trace durability have separate watermarks. Test missing/corrupt registered shard without deleting aggregate evidence. |
| Storage | available, read-only, locked, full, unavailable, migrating, incompatible | Retry only bounded transient failures; block/stop producer under backpressure. Migration is transactional or recoverably staged, with backup/version checks. Never downgrade silently. Test full disk simulation, reader/writer contention, interrupted migration. |
| Worker/job | queued, leased, running, heartbeat-stale, stopping, succeeded, failed, cancelled, unknown | Leases carry fencing generations so stale workers cannot commit after reassignment. Timeouts do not prove process death. Reconcile PID identity and job IDs before signalling. Test lost heartbeat and late completion. |
| Cancellation | requested, acknowledged, draining, finalized | Define safe boundaries and bounded shutdown. Preserve complete committed batches; incomplete work remains incomplete. Repeated cancellation is idempotent. Test cancellation during collection, export, training trial, and emulator run. |
| Resume | unsupported, restart-new-run, exact-resume-capable, validated-resume, rejected | MVP starts linked new runs. Exact resume requires cursor, RNG, recurrent/model state, pending writes, and fingerprints. Test that restoring counters alone is refused as exact resume. |
| Experiment candidate | draft, frozen, selection-scored, rejected, selected, final-pending, accepted, inconclusive, superseded | Frozen specs cannot mutate. Missing gates cannot pass. An accepted scientific result is distinct from an implemented feature. Test changes after freeze and incomparable incumbent protocols. |
| Protected evaluation | unreserved, reserved, started, partially-completed, completed, failed-consumed, recovery-approved | Atomic reservation uses full content identity. Recovery continues the same frozen suite and records access; no automatic lease reset. Test concurrent callers, aliases, stale workers, and cached retrieval. |
| Split/probe | draft, validated, frozen, exposed, retired | Hash and lineage immutable after freeze. Access policy spans raw and derived data. Exposure ledger survives run deletion. Exploratory pools never silently become independent held-out evidence. Test export and cache access after permission revocation. |
| Hypothesis/evidence | absent, uncommitted, committed-matching, changed, invalid-reference, verified-reference | Check working bytes and commit hash immediately before experiment launch. Results retain original stamps even if files later move/change. Test time-of-check changes. |
| Intervention | validated, installed, active, removing, restored, restoration-failed | Observe pre/post state explicitly. No overlapping incompatible interventions or reentrant global callbacks. On failed restoration quarantine/reload model. Test nested attempts and exceptions at every boundary. |
| Comparison/alignment | compatible, partially-compatible, ambiguous, unmatched, incompatible | Match topology, units, scope, tokenizer, source positions, and origins. Side-by-side display may be allowed when direct deltas are not. Test repeated digits, divergent generation, and changed quantizers. |
| Metric/statistical gate | defined, undefined-denominator, insufficient-coverage, unsupported, missing, nonfinite, pending, pass, fail | Preserve reason and denominator. No inference from missing checks. Intervals, calibration, and power require declared assumptions. Test all-null buckets, single-class labels, zero norms, and exact thresholds. |
| Cache/query | empty, loading, fresh, stale, invalidated, failed | Key caches by run revision/watermark, spec, permissions, and capabilities. Consistent snapshots cannot mix bank counts and denominators from different commits. Test permission changes and watermark changes mid-query. |
| UI | no-runs, loading, ready, empty-filter, unobserved-bank, missing-capture, unsupported-view, stale-live, disconnected, error | Preserve selected stable IDs only if still valid. Cancel obsolete requests and reject out-of-order responses. Explain unavailable actions and provide table fallback. Test fast filter changes and reconnect after run completion. |
| Export/bundle | requested, validating-access, writing-temp, verified, published, failed, cancelled | Atomic final publication; never overwrite unrelated paths. Validate referenced assets/checksums and archive paths. Reference-only/portable/rerunnable remain separate labels. Test interrupted export, missing assets, and incompatible versions. |
| Resource budget | below-limit, approaching, reached, exceeded, unknown | Define per-job/session ownership and accounting units. Stop new work at hard cap, safely drain existing writes. A budget cap does not turn truncated evidence into complete evidence. Test cap crossing in concurrent workers. |
| Environment | available-verified, available-untested, absent, incompatible, denied, transient-failure | Record CPU/MPS/browser/compiler/emulator/device separately. Missing capability blocks only dependent tasks. Test unavailable tools without fabricated success or endless retry. |
| Feature implementation | not-started, in-progress, implemented-unverified, verified, blocked, regressed | Verification links to current code/spec/capability versions; relevant changes invalidate stale evidence. Regression reopens a feature. Audit ledger totals without equating implementation state to scientific outcomes. |

### Cross-state invariants

- A run's status, aggregate watermark, trace coverage, and scientific outcome are returned together in APIs and exports. A green execution status cannot hide incomplete required evidence.
- Publication of a checkpoint, recipe, report, bundle, or candidate occurs only after its referenced durable assets exist and are checksummed. Never expose a partial artifact as final.
- Deletion/retention is an explicit maintenance operation: refuse deletion of active jobs and required audit records, retain tombstones for referenced runs, and report dangling external references. Do not garbage-collect protected leases or evidence to clear an inconvenient history.
- Read-only queries never mutate models, launch trials, consume protected-eval leases, or silently repair scientific data. Repair/recovery commands record before/after state.
- Concurrency uses database constraints/transactions and leases, not a browser button's disabled state. Lock ordering and bounded retries prevent deadlocks; stale owners cannot publish after a replacement owner wins.
- Data joins include split/version, run, sample, invocation, source/target position, mode, and stage as applicable. Reused row numbers or file paths are not identities.
- Scientific output distinguishes observed negative result, implementation error, execution failure, missing evidence, and cancelled work. None is automatically a “win” or an ordinary accuracy failure.

### Mandatory state-transition test deliverable

Create a machine-readable state/transition catalog linked to feature IDs. For each entity above specify allowed transitions, initiating command/event, guard, side effects, durable transaction boundary, retry/idempotency behavior, timeout policy, cleanup, and user-visible representation. Cover normal, invalid, duplicate, concurrent, cancellation, and crash-recovery transitions with meaningful tests. Use deterministic fault injection at transaction/write/intervention boundaries, not fragile timing sleeps.

Add a state-coverage report to the implementation ledger. Each new feature must identify which existing states it uses and any new state/transition it introduces. All asynchronous UI paths need loading/empty/error/stale handling; all mutating commands need rollback or explicit recoverable partial completion. This catalog and its actual tests are required for final acceptance; the prose table alone does not prove runtime coverage.

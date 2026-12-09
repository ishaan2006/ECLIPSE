# FFN Observatory interface contracts (versioned)

Each contract names its version. Breaking changes bump the version and add a migration note.

## identity v1 (`tools/ffn_observatory/identity.py`)
- Bank identifiers: `layer:<L>/routed:<E>`, `layer:<L>/anchor`, `layer:<L>/dense`. Canonical; unlike identifiers are
  rejected.
- `BankTopology(bank_identifier, layer_index, bank_kind, expert_index, neuron_count)`; `ModelTopology(model_fingerprint, banks)`.
- Neuron identity = (model_fingerprint, layer, bank_kind, expert, neuron index); neuron indices zero-based per bank.

## batch context v1 (`context.py`)
- `BatchContext(batch_ordinal, sample_ids, valid_mask[B,T] bool, observe_mask[B,T] bool, phase, group_label, token_ids)`.
- Observation rows `v = valid & observe`. Validity is never inferred from token IDs.

## observer protocol v1 (duck-typed; used by `train/stage3_model.py`)
- `record_routing(layer_index, expert_indices[B,T])` once per routed layer per forward.
- `record_routed_bank(layer_index, expert_index, final_values[B,T,W], stage_values=..., selection_mask=..., quantization=...)`.
- `record_anchor_bank(layer_index, final_values, stage_values=..., selection_mask=..., quantization=...)`.
- `quantization` is a dict matching `QuantizationSpec` (scale, code_minimum, code_maximum, zero_point, representation).
- Stage names: `pre_mask`, `masked`, `pre_clamp_codes`. Selection passed separately.
- Session methods (also used by the runner): `begin_batch`, `end_batch` (returns BatchRecord), `abort_batch`.

## accumulator and reducer v1 (`aggregate.py`)
- `reduce_bank_observation(...)` returns a BankAccumulator for one batch. `merge` is associative and order-independent for
  integer counts; moments follow Chan et al.
- Integer fields: finite, nonfinite, activation, positive, negative, zero (int64, checked). Optional counters: selected,
  pre_mask_nonzero, masked_nonzero, quantization_zero, saturation, boundary (present only when captured).
- Float fields: sum_abs, active_sum, active_abs_sum, mean, m2, minimum, maximum (NaN means unobserved).

## batch record and commit v1 (`session.py`, `storage.py`)
- `BatchRecord(batch_ordinal, sample_ids, phase, layer_opportunities, bank_accumulators, skipped_bank_identifiers,
  observation_row_count, epsilon, banks_quantization)`.
- `batch_payload_sha256(record)` defines idempotency. Changing any field changes the checksum.

## storage schema v1 (`storage.py`)
- Tables: `runs`, `banks`, `layer_stats`, `neuron_stats`, `committed_batches`. `SCHEMA_VERSION = 1`.
- Readers reject any other version. Migrations are not implemented; a new version requires a new migration entry.
- Counts are SQLite INTEGER (64-bit). Moments are REAL with NULL for unobserved.

## manifest v1 (`runner.py`, `storage.py`)
- Keys: schema_version, run_id, status (running, completed, aborted, failed, interrupted), result_label (`[host]`),
  adapter capability summary, scope, trace_policy, epsilon, device, dtype (actual parameter dtype), input
  (sha256 of the parsed bytes, record count, token_provenance), provenance (config and checkpoint hashes, checkpoint
  format and metadata, parameter dtype, resolved config, config variant), parent_run (run_id, path, status) or null,
  git revision and dirty flag, dependency versions, topology hash, batch counters, timestamps.
- `interrupted` is assigned on reconciliation of a dead writer, with an interruption note; no completion is claimed.

## CLI v1 (`__main__.py`)
- `collect --adapter stage3-sequence --config --checkpoint --input --input-provenance --output [--device --epsilon --batch-size --pad-token-id --parent-run]`
- `inspect --run DIR --bank BANK_ID [--limit N]` (reconciles a dead writer first)
- `verify --run DIR` (read-only invariant checks; exit 1 if any violation)
- `export --run DIR --format csv --output FILE`
- Preparation (separate module): `python -m tools.ffn_observatory.prepare_stage3_chat_input`
- Validation (separate module): `python -m tools.ffn_observatory.validate_trained_checkpoint`
- Exit status 0 success; 2 for validation or runtime error with message on stderr.

## research gate v1 (`research/gates.py`)
- `evaluate_paired_selection_gate(incumbent, candidate, incumbent_mode, candidate_mode, protocol)`; protocol version string
  recorded in each result. Defaults: net gain >= 5 rows, one-sided exact sign-test p < 0.1.
- `evaluate_final_no_regression(metrics)`: 45-token loss <= 3.858, story loss <= 4.239, syntax >= 0.98.

## hypothesis stamp v1 (`research/hypotheses.py`)
- Statuses: absent, uncommitted, changed, committed-matching. Only committed-matching is accepted.

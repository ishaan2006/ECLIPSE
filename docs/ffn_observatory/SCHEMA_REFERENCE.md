# FFN Observatory schema reference (schema_version 1)

This file documents every persisted file and table a run or bundle writes, and the policy for versions. It is checked
by `tests/test_ffn_observatory_schema_doc.py`: that test creates a real offline run, reads its SQLite tables with
`PRAGMA table_info` and its manifest keys from `manifest.json`, and fails if a real table, column or key is missing here,
or if a documented one does not exist. Change this file and the code together.

Units and labels: counts are integers (exact, 64-bit in SQLite). Sums are REAL. Every result is `[host]`. Storage and
cell-level null semantics are stated per column; an empty CSV cell has the same meaning as SQL NULL.

---------------------------------------------------------------------------------------------------

## 1. Run directory layout

```text
<run>/
  manifest.json      JSON document, schema_version 1 (section 2)
  stats.sqlite       SQLite database, schema_version 1 (section 3)
  writer.lock        present only while a writer is alive (JSON: pid, created_utc); removed on finish or reconciliation
  trace/             Parquet trace shards; not created when trace_policy is "off" (section 5)
```

Files a user adds (for example `neurons.csv` from `export`) are not part of the schema. `export` writes CSV from the
database, never back into it (section 4).

---------------------------------------------------------------------------------------------------

## 2. manifest.json

Written atomically (temporary file, then rename). `status` is one of `running`, `completed`, `aborted`, `failed`,
`interrupted`. Only `completed` means the run finished with all required batches committed. A reconciled dead writer
becomes `interrupted` with an `interruption_note`.

### 2.1 Top-level keys

| Key | Type | Null semantics and meaning |
|---|---|---|
| `schema_version` | integer | Always 1 for this version. Readers refuse other values. |
| `run_id` | string | `ffn-<12 hex of model fingerprint>-<8 hex of output path>`. Stable for the same config, checkpoint and output path. |
| `status` | string | One of the five statuses above. |
| `result_label` | string | Always `[host]`. |
| `adapter` | object | Capability summary: `adapter_id`, `adapter_version`, eligibility rules, `not_supported` list, `stages`, `quantization_dependent_counters`. |
| `scope` | string | `corpus_positions` (observed positions are the explicit input's valid positions). |
| `trace_policy` | string | `off` for every run this CLI produces. |
| `epsilon` | number | Activity threshold. A value is active when it is finite and `abs(value) > epsilon`, read after masking and quantization. |
| `device` | string | Requested device, for example `cpu` or `mps`. |
| `dtype` | string | Actual parameter dtype (for example `float32`). |
| `batch_size` | integer | Records per batch as requested. |
| `budgets` | object | `max_samples`, `max_tokens` (null when not set), `selected_samples`, `selected_tokens` (counts actually observed). |
| `pad_token_id` | integer | Padding ID; padding rows are excluded from observations. |
| `input` | object | Section 2.2. |
| `provenance` | object | Section 2.3. |
| `parent_run` | object or null | Null for a fresh run. For a restart: `run_id`, `path`, `status` of the parent (conditional on `--parent-run`). |
| `git` | object | `revision` (commit hash or null when unavailable) and `dirty` (boolean). |
| `dependency_versions` | object | `torch`, `numpy` versions used. |
| `topology_sha256` | string | Hash of the bank topology (bank identifiers, kinds, neuron counts). |
| `topology_summary` | object | `bank_count`, `layers` (list of layer indices). |
| `weights_note` | string | States that the checkpoint was supplied explicitly and its training provenance is not verified. |
| `processed_batches` | integer | Batches attempted. |
| `committed_batches` | integer | Batches whose aggregate transaction committed. |
| `failed_batches` | integer | Batches discarded after a forward or write failure. |
| `omitted_batches` | integer | Batches not processed because of a budget. |
| `finished_at_utc` | string or null | Conditional: absent while running; UTC timestamp when finished; null for reconciled interrupted runs. |
| `interruption_note` | string | Conditional: present only for `interrupted` runs. States that no completion is claimed. |

### 2.2 `input` keys

| Key | Type | Meaning |
|---|---|---|
| `path` | string | Path of the explicit input JSONL as given on the command line. Local absolute paths are stored (see PRIVACY_AND_STORAGE.md). |
| `sha256` | string | SHA-256 of the input file bytes. |
| `source_record_count` | integer | Records in the file. |
| `record_count` | integer | Records observed after any budget. |
| `token_provenance` | object | `kind` (`tokenizer` or `external`), `source` (path of the provenance file), `source_sha256`, and either `tokenizer_sha256` or `vocabulary_provenance` (free text). Conditional on the kind. |

### 2.3 `provenance` keys

| Key | Type | Meaning |
|---|---|---|
| `config_path` | string | Config path as given. |
| `config_sha256` | string | Hash of the config bytes. |
| `config_variant` | string or null | `selected_variant` from a wrapper config; null for a flat config. |
| `checkpoint_path` | string | Checkpoint path as given. |
| `checkpoint_sha256` | string | Hash of the checkpoint bytes. |
| `checkpoint_format` | string | `bare-state-dict` or `training-wrapper:model_state_dict`. |
| `checkpoint_metadata` | object | `arm_name` and `iteration` when present in a wrapper; empty otherwise. |
| `embedded_config_defaulted_keys` | list of strings | Keys absent from a wrapper's embedded config that were accepted because they are on the legacy allowlist (`runner.LEGACY_ABSENT_CONFIG_FIELD_VALUES`). Empty list when none. |
| `resolved_config` | object | The architecture actually built (all `Stage3Config` fields). |
| `parameter_dtype` | string | Dtype of the loaded parameters. |

---------------------------------------------------------------------------------------------------

## 3. stats.sqlite

Created inside one `BEGIN IMMEDIATE` transaction. `PRAGMA foreign_keys = ON`. Aggregates are merged per batch in one
transaction; a batch is either fully committed or absent.

### SQLite table `runs`

One row per run.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `run_id` | TEXT, primary key | not null | Same as `manifest.run_id`. |
| `schema_version` | INTEGER | not null | Must equal 1; readers refuse other values. |
| `status` | TEXT | not null | Same statuses as the manifest. Updated in the same transaction as the commit or finish. |
| `last_committed_batch` | INTEGER | null | Ordinal of the last committed batch; NULL before the first commit. |
| `epsilon` | REAL | not null | Threshold used for activity counts. |
| `metadata_json` | TEXT | not null | JSON of `topology_summary` (`bank_count`, `layers`). |

### SQLite table `banks`

One row per bank in the topology. Bank identifiers are canonical: `layer:<L>/routed:<E>`, `layer:<L>/anchor`, or
`layer:<L>/dense`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `bank_identifier` | TEXT, primary key | not null | Canonical bank identifier. |
| `layer_index` | INTEGER | not null | Layer of the bank. |
| `bank_kind` | TEXT | not null | `routed`, `anchor`, or `dense`. |
| `expert_index` | INTEGER | null | Expert index for routed banks; NULL for anchor and dense banks. |
| `neuron_count` | INTEGER | not null | Neurons in the bank. |
| `bank_opportunities` | INTEGER | not null, default 0 | Valid observed rows that could reach this bank (routed banks count only rows routed to the expert). |
| `stage_capabilities_json` | TEXT | null | JSON list of stage names the bank reported. NULL until the bank is first observed. |
| `quantization_json` | TEXT | null | JSON of the quantization spec (scale, code range, zero point, representation). NULL when the bank has no quantization. |

### SQLite table `layer_stats`

| Column | Type | Null | Meaning |
|---|---|---|---|
| `layer_index` | INTEGER, primary key | not null | Layer. |
| `opportunities` | INTEGER | not null, default 0 | Valid observed rows of the layer (the "layer opportunities" denominator). |

### SQLite table `neuron_stats`

One row per neuron, keyed by (`bank_identifier`, `neuron_index`); `neuron_index` is zero-based within the bank.

| Column | Type | Null | Meaning and null semantics |
|---|---|---|---|
| `bank_identifier` | TEXT, primary key part | not null | Bank of the neuron. |
| `neuron_index` | INTEGER, primary key part | not null | Zero-based index within the bank. |
| `finite_count` | INTEGER | not null, default 0 | Finite observed values. |
| `nonfinite_count` | INTEGER | not null, default 0 | NaN or infinite observed values. Counted, never silently dropped. |
| `activation_count` | INTEGER | not null, default 0 | Activity numerator: finite values with `abs(value) > epsilon`. |
| `positive_count` | INTEGER | not null, default 0 | Finite values above zero. |
| `negative_count` | INTEGER | not null, default 0 | Finite values below zero. |
| `zero_count` | INTEGER | not null, default 0 | Finite values equal to zero. |
| `selected_count` | INTEGER | null | Selection counter. NULL when the adapter does not capture selection. Never 0 for "not captured". |
| `pre_mask_nonzero_count` | INTEGER | null | Nonzero before masking. NULL when not captured. |
| `masked_nonzero_count` | INTEGER | null | Nonzero after masking. NULL when not captured. |
| `quantization_zero_count` | INTEGER | null | Values quantized to zero. NULL without quantization. |
| `saturation_count` | INTEGER | null | Values clamped at the code range. NULL without quantization. |
| `boundary_count` | INTEGER | null | Values on a code boundary. NULL without quantization. |
| `sum_abs` | REAL | not null, default 0 | Sum of absolute finite values. |
| `active_sum` | REAL | not null, default 0 | Sum of the values that count as active (finite, `abs(value) > epsilon`). |
| `active_abs_sum` | REAL | not null, default 0 | Sum of absolute values of the active values. |
| `mean` | REAL | null | Mean of finite values. NULL when no finite value was observed. |
| `m2` | REAL | null | Second central moment accumulator (Chan et al.). NULL when unobserved. |
| `minimum` | REAL | null | Minimum finite value. NULL when unobserved. |
| `maximum` | REAL | null | Maximum finite value. NULL when unobserved. |

Rates are not stored. A rate is computed at read time: conditional rate = `activation_count / bank_opportunities`; global
rate = `activation_count / layer_opportunities`. A zero denominator gives "not observed" (NULL), never 0.

### SQLite table `committed_batches`

One row per committed batch. Sample identifiers are not stored (section 6).

| Column | Type | Null | Meaning |
|---|---|---|---|
| `batch_ordinal` | INTEGER, primary key | not null | Batch number in run order. |
| `payload_sha256` | TEXT | not null | Checksum over the batch header (including its sample identifiers), every bank's counts and moments. A rerun of the same batch must produce the same checksum; a different one is a conflict. |
| `observation_row_count` | INTEGER | not null | Valid observed rows in the batch. |
| `sample_count` | INTEGER | not null | Samples in the batch. |

### SQLite table `trace_shards`

Registry of Parquet trace shards. Empty for every run this CLI produces (`trace_policy` is `off`).

| Column | Type | Null | Meaning |
|---|---|---|---|
| `shard_id` | INTEGER, primary key | not null | Shard number. |
| `relative_path` | TEXT | not null, unique | Path under the run directory, for example `trace/part-000001.parquet`. |
| `row_count` | INTEGER | not null | Rows written to the shard. |
| `sha256` | TEXT | not null | Checksum of the closed shard file. |
| `status` | TEXT | not null | `committed` (registered and verified) or `corrupt`. Only `committed` shards are queryable. |

---------------------------------------------------------------------------------------------------

## 4. Export (CSV)

`export --format csv` writes one row per neuron of every bank. Header columns are fixed in `export.CSV_COLUMNS`:
`bank_identifier, layer_index, bank_kind, expert_index, neuron_index, bank_opportunities, layer_opportunities,
finite_count, nonfinite_count, activation_count, conditional_rate, global_rate, ...` plus the optional stage counters and
moments. An empty cell means unavailable (NULL in SQLite), never zero. Rates are computed at export time with the
denominator rule above. The CSV is a derived view; it is not read back by any command.

---------------------------------------------------------------------------------------------------

## 5. Parquet trace shards (`trace/*.parquet`)

- Written only by `TraceShardWriter` in `storage.py`: a temporary file, `fsync`, checksum, atomic rename, then one
  `trace_shards` registration. A crash before registration leaves an orphan shard, which is quarantined on the next
  writer open. Unregistered or checksum-invalid shards are never included in a query.
- No column schema is fixed in code: the writer stores whatever Arrow table its caller passes. The collect command never
  uses it, so no run produced by this CLI has trace shards. Any future trace schema must add a section here and a
  registry test before use.

---------------------------------------------------------------------------------------------------

## 6. Bundles (`bundle create`)

A bundle is a directory or a ZIP file with this layout:

| Path | Content |
|---|---|
| `investigation.json` | Specification: `schema_version`, `bundle_type`, `source_runs` (each with `run_id`, `fingerprint` = SHA-256 of the run's manifest, `status`), `result_label`, `assets` (each with `path`, `sha256`, `size_bytes`). |
| `README.md` | Fixed text stating the bundle type. Nothing is executed on import. |
| `checksums.json` | `{"algorithm": "sha256", "files": {path: sha256}}` for every other file, including `investigation.json` and `README.md`. |
| asset paths | The bundled files, for example `run/manifest.json` and `run/stats.sqlite`. |

Bundle types: `reopenable` (what `bundle create` writes), `portable-inspection` (requires a SQLite asset),
`rerunnable-with-external-inputs` (requires declared external inputs). `bundle validate` checks the schema version, the
type, the member set (no missing or extra files), every SHA-256, and asset size and checksum metadata. `bundle unpack`
validates first, then extracts into a new directory and never overwrites.

### Bundle `investigation.json` keys

| Key | Type | Meaning |
|---|---|---|
| `schema_version` | integer | Always 1; other values are refused. |
| `bundle_type` | string | `reopenable`, `portable-inspection`, or `rerunnable-with-external-inputs`. |
| `source_runs` | list of objects | Each object has `run_id`, `fingerprint` (SHA-256 of the run's manifest) and `status`. |
| `result_label` | string | Label copied from the source run's manifest (`[host]`). |
| `assets` | list of objects | Each object has `path`, `sha256` and `size_bytes`; these match `checksums.json`. |

Refused at create or read: absolute or `..` paths, backslashes, symlinks, duplicate members, reserved names, path parts
`weights`, `checkpoints`, `credentials`, `secrets`, `auth`, `corpus`, `raw_text`, files ending in `.pt`, `.pth` or
`.safetensors`, raw-text folders (`raw`, `texts`, `corpus`), and any asset containing `BEGIN PRIVATE KEY`, `api_key` or
`password` (case-insensitive).

---------------------------------------------------------------------------------------------------

## 7. Version and migration policy

- `SCHEMA_VERSION = 1` in `storage.py` (database and manifest) and in `bundle.py` (investigation specification).
- Writers: `RunStore.open` in writable mode applies registered migrations inside one transaction, then sets the new
  version. Version 1 has no migrations (`_SCHEMA_MIGRATIONS` is empty).
- Read-only open of an older version raises `IncompatibleSchemaError` ("requires migration"); nothing is migrated.
- A version above the tool's (for example 99) is refused with "is not supported (expected 1)", in writable and read-only
  mode. Observed on a copy with `schema_version` set to 99: exit 2, no data read.
- A downgrade is never performed. A new schema version needs a new migration entry, a new section in this file, and a
  test that this document's keys match the new schema.
- Bundles follow the same rule: an unknown `schema_version` in `investigation.json` is refused.

---------------------------------------------------------------------------------------------------

## 8. What is not in the schema

- Token IDs, token text, prompts, generated text, logits, and per-position activations.
- Sample identifiers as values (they enter only the batch checksum).
- Protected or evaluation split rows. No table has a split column; the collect path reads only the explicit input file you
  pass (see PRIVACY_AND_STORAGE.md).

For what is stored, where, and how long, read `PRIVACY_AND_STORAGE.md`. For commands, read `QUICKSTART.md`. For failures
and their messages, read `TROUBLESHOOTING.md`.

# FFN Observatory: privacy and storage

What the observatory writes to disk, where, what text it keeps, how protected data is treated, and how runs are kept,
bundled and deleted. Sizes are measured on the development Mac [host]. Schema details are in `SCHEMA_REFERENCE.md`.

## 1. Summary

- Runs store aggregates, not text. The SQLite database holds integer counts and floating-point moments per neuron and
  per batch. Token IDs, token text, prompts, generations, logits and sample identifiers are not stored as values.
- The manifest stores local paths, file hashes and provenance. Local absolute paths are recorded, so a run reveals the
  folder layout of the machine that made it.
- Nothing leaves the machine. The server (`serve`) binds to 127.0.0.1 and is read-only. No command makes a network call.
- Storage grows with the number of neurons and runs, not with the number of tokens (section 5).

## 2. What is stored, and where

| Item | Location | Stored? | Notes |
|---|---|---|---|
| Neuron counts and moments | `<run>/stats.sqlite`, table `neuron_stats` | yes | Integers and REAL per neuron. No input values. |
| Per-bank and per-layer denominators | `banks`, `layer_stats` | yes | Opportunity counts. |
| Batch checksums | `committed_batches.payload_sha256` | yes (a checksum) | Computed over sample identifiers and aggregates; the identifiers themselves are not written. |
| Sample count per batch | `committed_batches.sample_count` | yes | A count only. |
| Input file path | `manifest.json` `input.path` | yes | Absolute path as given; reveals local folder names. |
| Input file hash and record counts | `manifest.json` `input` | yes | Hash of the file bytes, not the bytes. |
| Vocabulary provenance text | `manifest.json` `input.token_provenance.vocabulary_provenance` | yes | Free text you provide, for example "synthetic quickstart fixture vocabulary". Do not put sensitive text here. |
| Checkpoint and config paths and hashes | `manifest.json` `provenance` | yes | Paths and SHA-256 values; weights are not stored. |
| Git revision and dirty flag | `manifest.json` `git` | yes | Shows which code produced the run. |
| Token IDs | input JSONL only | no | Read to run the model; never written to the run. |
| Token text, prompts, generations, logits | nowhere | no | Not captured by any adapter in this version. |
| Model weights | your checkpoint only | no | Never copied into a run or a bundle (bundles refuse `.pt`, `.pth`, `.safetensors`). |
| Trace shards (per-position data) | `<run>/trace/` | not produced | `trace_policy` is `off`; the trace writer exists but no command calls it. |
| Exported CSV | a path you choose | yes, if you export | A derived view of the aggregates. Keep it with the run. |
| Bundles | a path you choose | yes, if you bundle | Manifest, aggregate database, checksums and a README. |
| Server logs | the path you redirect to | yes, if you redirect | The quickstart writes `serve-a.log` in the output root. |

## 3. Text that is and is not persisted

- Input text does not reach the run. The collect path reads token IDs from the JSONL file; it never reads text fields
  (`sample_id` is the only string it uses, and it is hashed into the batch checksum).
- Sample identifiers can be recovered from `payload_sha256` only by guessing them and recomputing the checksum. Short or
  guessable identifiers are therefore weakly protected. Use opaque identifiers for sensitive corpora.
- The offline quickstart checks this property: after a run, the sample identifiers of the fixture do not appear as byte
  strings in any run file (see `tests/test_ffn_observatory_schema_doc.py::test_run_files_contain_no_sample_identifiers`).

## 4. Protected and evaluation splits

- The observatory does not choose inputs. It reads exactly the file you pass with `--input`, and no other split file.
- No table or manifest field identifies a split role. A run therefore cannot show which split it came from, except
  through the input path and hash you supply. Record the split name in the input file name or in
  `vocabulary_provenance` if you need that later.
- Research tools that read split rows go through the split access guard (`research/split_access.py`). It is default
  deny: training and selection have their own permitted purposes, the probe split is refused for selection search, and
  the final evaluation split is never readable through the guard. Every attempt is logged with principal, purpose, split
  and decision; the log never contains row text. The guard governs tool-managed access only; it does not stop someone who
  reads files directly.
- Bundles and exports do not expand permissions. A bundle contains the run manifest and aggregate database. It does not
  contain the input file or any token IDs, but the manifest's `input.path` and hash still identify the input. Share a bundle
  only with people permitted to know that input's split.
- Running `collect` on a protected split is a policy decision for the owner of that split, not something the tool
  enforces. The tool refuses only the structural problems listed in TROUBLESHOOTING.md.

## 5. Disk growth

Measured on the real S3-T19b walkthrough [host]: 6 layers, 24 banks, 6144 neurons, 22 batches, 11,234 observed rows.

| File | Size |
|---|---|
| `stats.sqlite` | 962,560 bytes (about 0.92 MiB) |
| `manifest.json` | 3,868 bytes |
| `neurons.csv` (export, optional) | 1,466,389 bytes |
| Whole run directory with the CSV | 2.4 MiB |
| Bundle ZIP (manifest + database) | 948 KiB |

Growth rules:

- The aggregate database grows with (neurons × fixed row size) plus a fixed number of batch rows. It does not grow with
  the number of tokens, so a larger corpus adds batches but not many more bytes. Measured sizes above are for one run.
- The fixture run (2 layers, 56 neurons, 2 batches) uses about 53 KB of SQLite pages [host].
- CSV export is proportional to neurons and is the largest optional file. Delete exports you no longer need.
- Trace shards would grow with observed rows, but they are not produced in this version.
- A rerun creates a new run directory; collect refuses existing outputs.

## 6. Retention and deletion

- There is no automatic retention. Runs stay until you delete them.
- Deleting a run is a manual `rm -r` of its directory. The tool has no delete command in this version, and it does not
  write tombstones.
- Runs reference their parents by path (`parent_run.path`). If a parent is deleted, the child keeps a dangling reference,
  and `verify` on the child does not check the parent. Keep an interrupted or failed parent until its restart completes.
- If a bundle, report or decision cites a run, keep the run or keep the bundle as the evidence, and say which one you kept.
- Deleting a run never touches the split access log, which the research guard writes to a path its caller chooses.
- Bundles are independent copies. Deleting the run does not change a bundle, and deleting a bundle does not affect the
  run.
- Writers leave `writer.lock` while alive; a stale lock from a dead process is cleared by the next `verify` or `inspect`
  (see TROUBLESHOOTING.md, interrupted runs).

## 7. Access and network

- `serve` binds to 127.0.0.1 only, is read-only, and answers `/api/health` and `/api/runs` plus per-run paths. It does not
  accept uploads. Anyone with local access to the machine can read runs; the server adds no authentication.
- `verify`, `inspect`, `export`, `compare` and `bundle validate` open SQLite with `mode=ro`.
- `collect` and `bundle unpack` never overwrite existing paths. `bundle create` refuses an existing directory, but a
  `--output` path ending in `.zip` that already exists is replaced (known limitation, section 9).
- The tool makes no network requests and reads no environment credentials.

## 8. Checklist before sharing a run or bundle

1. Check `manifest.json` `input.path` and `provenance` paths for local folder names you do not want to share.
2. Confirm the input's split is permitted for the people receiving the bundle.
3. Remove any CSV export that is not needed, or share it only with the same people.
4. Run `bundle validate` on the bundle you are sending.

## 9. Known limitations (storage and privacy)

- `bundle create --output X.zip` replaces an existing file at X.zip without a warning. Choose a new name.
- No retention or delete command exists, and no tombstones are written. Deletion is manual.
- Local paths in manifests are not redacted.
- The sample-identifier checksum can be attacked for guessable identifiers (section 3).
- The measured overhead report for the collector comes from task F11M and is not repeated here.

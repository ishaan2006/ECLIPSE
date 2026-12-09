# FFN Observatory troubleshooting

Each entry gives the symptom, the cause, what the tool does, and the fix. Messages are quoted from the CLI
(`python -m tools.ffn_observatory ...`). Exit status 2 means a validation or runtime error with the message on stderr.
Exit status 1 from `verify` means persisted invariants failed. Start with QUICKSTART.md; its offline walkthrough is the
reference for a working setup.

Verification labels in this file: "observed" means reproduced on the development Mac in this worktree. "from tests"
means an existing or new automated test covers the case. Nothing here is a device result.

---------------------------------------------------------------------------------------------------

## 1. Missing shared assets or links in a new worktree (D029)

**Symptom.** `zsh: no such file or directory: .venv/bin/python` (exit 127). Or reference tests fail at collection
because `third_party/` or `CEdev/` is missing (observed in a fresh worktree; see the D029 record in
`agent_state/ffn_observatory/DECISIONS.md`).

**Cause.** Gitignored assets are not copied into a new git worktree.

**Fix.** Link them from the main checkout. Do not `git add` these links.

```sh
for d in .venv third_party CEdev datasets eclipse_private; do ln -sfn /Users/ishaandixit/TIG1/$d $d; done
mkdir -p build && ln -sfn /Users/ishaandixit/TIG1/build/P5-T01.1 build/P5-T01.1
```

Link only the `build/` subdirectories you need. Do not link the whole `build/` directory: tests and runs would write into
the shared one. The real checkpoint for QUICKSTART section B is read through `CHECKPOINT=...`; it does not need a link.

**Check.** `test -x .venv/bin/python && echo ok` prints `ok`.

---------------------------------------------------------------------------------------------------

## 2. Output root is not clean (repeated or interrupted walkthrough)

**Symptom.** The first walkthrough block prints `output root ... is not clean` and exits 1.

**Cause.** `collect`, `quickstart_fixture` and `bundle unpack` refuse existing output paths. This protects completed runs.

**Fix.** Choose a new `OUT_ROOT`, or remove the old output root by hand after checking it contains nothing you need:

```sh
ls "$OUT_ROOT"   # look first
```

Then delete the directory yourself (`rm -r "$OUT_ROOT"`). The guide does not delete anything for you.

**Observed.** `collect --output <existing run>` exits 2 with `refusing to overwrite existing run <path>`; the existing run is
unchanged (its `verify` still reports `violations=0` afterwards).

---------------------------------------------------------------------------------------------------

## 3. Port in use (`serve`)

**Symptom.** `error: cannot listen on 127.0.0.1:8765 (Address already in use); choose another --port` (exit 2).

**Cause.** Another process, often an earlier `serve` that was not stopped, holds the port.

**Fix.** Find the holder and stop it, or pick another port with `--port`. The quickstart uses `PORT` (default 8765); set
`PORT=8766` in the environment for one run.

```sh
lsof -nP -iTCP:8765 -sTCP:LISTEN   # shows the process holding the port
```

**Observed and from tests.** The message above was observed with a second `serve` on a busy port (exit 2). The test
`test_serve_on_a_port_in_use_fails_with_a_clear_message` covers it.

**Note.** `serve` binds only to 127.0.0.1 and is read-only. A `curl` that succeeds on a port after a failed `serve` may be
a different process. Check the serve log (`serve-a.log` in the output root) before trusting a response.

---------------------------------------------------------------------------------------------------

## 4. Device unavailable (`--device`)

**Symptom.** `error: Torch not compiled with CUDA enabled` for `--device cuda` on a Mac. For `--device mps` on a machine
without Metal Performance Shaders, PyTorch should raise a similar device error (not observed here: this Mac has MPS).

**Cause.** The requested device is not present in this PyTorch build.

**What the tool does.** It exits 2 before creating the output directory. Observed for `--device cuda`: the output path did
not exist afterwards.

**Fix.** Use `--device cpu`, which is the default and the device used by the offline walkthrough. Check MPS on Apple
Silicon with `.venv/bin/python -c "import torch;print(torch.backends.mps.is_available())"` (observed `True` on the
development Mac). MPS and CPU counts can differ slightly (VALIDATION.md).

---------------------------------------------------------------------------------------------------

## 5. Schema version mismatch

**Symptom.** `error: schema version 99 is not supported (expected 1)` (exit 2) from `verify`, `inspect`, `export`, or
`serve`.

**Cause.** The run's `runs.schema_version` differs from the tool's `SCHEMA_VERSION` (1). Schema version 1 has no
migrations. A newer run needs a newer tool; an older run needs a migration entry that does not exist yet.

**What the tool does.** It refuses. It never downgrades silently. Read-only commands never migrate.
A run with a version below the tool's, opened read-only, reports `requires migration` (from code; no such run exists yet).

**Fix.**
- Use the tool version that wrote the run (check the manifest's `git` and `dependency_versions` fields).
- Or re-collect as a new run with `--parent-run <old run>`. This keeps the old run as evidence.
- Do not edit `schema_version` by hand. Observed: a copy of a run with `schema_version` set to 99 is refused with the
  message above and no data is read.

---------------------------------------------------------------------------------------------------

## 6. Interrupted run reconciliation

**Symptom.** A run's manifest says `status: running` but no collection process is alive. Or `verify` and `inspect` show
`status=interrupted`.

**Cause.** The writer process died (crash, kill, power loss) before finishing. A run is never marked completed from
the presence of files.

**What the tool does.** On `verify` or `inspect`, `reconcile_interrupted_run` checks whether the writer lock names a live
process. If not, it marks the run `interrupted`, adds an `interruption_note` (no completion claimed), and removes the
writer lock. A live writer, or an already terminal run, is left unchanged.

**Observed.** A copy of a completed run was edited to `running` with no live writer. `verify` printed
`status=interrupted`, `violations=0`, and rewrote the manifest's status to `interrupted`.

**From tests.** Ctrl-C during collection leaves the run `aborted` and keeps its complete committed batches
(`test_interrupted_collection_is_recorded_as_aborted_and_keeps_committed_batches`).

**Fix.** Do not use an interrupted run as final evidence. Restart as a linked new run:

```sh
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory collect ... --output <new dir> --parent-run <interrupted run>
```

The new run records its parent in its manifest. Partial batches are never counted in aggregates.

---------------------------------------------------------------------------------------------------

## 7. Read-only storage

**Symptom A.** `error: [Errno 13] Permission denied: '<path>'` (exit 2) from `collect` when the output parent is not
writable.

**What the tool does.** It fails before any run data is written. Observed: the output directory did not exist afterwards.

**Fix.** Choose a writable output location, for example under `build/ffn_observatory/`.

**Symptom B.** Read-only commands fail on a copied run that is read-only.

**What the tool does.** `verify`, `inspect`, `export`, `compare`, `bundle validate` and `serve` open the SQLite database
with `mode=ro`. Observed: `verify` on a read-only copy of a completed run exited 0 with `violations=0`.

**Fix.** Read-only commands need only read access. Make a copy if you need a writable run, but never edit a completed run
to make it pass.

---------------------------------------------------------------------------------------------------

## 8. Checkpoint, config, or input problems

| Symptom | Cause | Behaviour | Fix |
| --- | --- | --- | --- |
| `[Errno 2] No such file or directory: <checkpoint>` (exit 2) | wrong path or the checkpoint is not built | Observed. No output directory is created. | Check `CHECKPOINT`; the real checkpoint is `build/S3-T19b/student_best.pt` in the TIG1 checkout. |
| `embeds a different architecture than the explicit config: ['copy_operator_scalar']` | a checkpoint trained before that field existed (commit fa57aac) | Accepted only when the explicit config value is 1.5, the legacy value. The key is listed in the run's `provenance.embedded_config_defaulted_keys`. Any other missing or differing key is refused (`runner.LEGACY_ABSENT_CONFIG_FIELD_VALUES`). | Use the explicit config with `copy_operator_scalar` 1.5, or fix the mismatch. |
| `unknown config keys [...]; refusing to ignore them` | config edited with keys the architecture does not know | refused (from tests: `test_config_with_unknown_key_is_refused`) | Use `train/configs/stage3_final.json` or a flat config with Stage 3 fields. |
| `invalid choice: 'stage3-sequnce'` (exit 2) | typo in `--adapter` | argparse refuses (quickstart corruption test) | Use `stage3-sequence`. |
| `duplicate sample_id` (exit 2) | input JSONL repeats an ID | refused, no output directory (from tests) | Make IDs unique. |
| token ID out of vocabulary, or a sequence longer than `max_seq_len` | input does not match the model | rejected, not truncated (from tests) | Re-tokenize with the same tokenizer; split long records. |

---------------------------------------------------------------------------------------------------

## 9. Bundle problems

| Symptom | Cause | Behaviour | Fix |
| --- | --- | --- | --- |
| `checksum mismatch: run/stats.sqlite` (exit 2) from `bundle validate` | a bundled file changed after creation | observed on a tampered copy; validation refuses; unpack refuses too | Recreate the bundle from the original run; never edit bundle contents. |
| `destination already exists` from `bundle unpack` | the destination is taken | refused | Choose a new destination. |
| `unsupported investigation schema` | bundle written with another schema version | refused | See section 5. |

---------------------------------------------------------------------------------------------------

## 10. Quickstart and documentation checks

- `tests/test_ffn_observatory_quickstart.py` runs the offline walkthrough exactly as written in QUICKSTART.md. If it
  fails, a documented command no longer works. Fix the command or the CLI, then rerun the test.
- The real-checkpoint walkthrough (QUICKSTART section B) is not run by the test. It was run once by hand; its exit codes
  are recorded in the F12 report, not here.

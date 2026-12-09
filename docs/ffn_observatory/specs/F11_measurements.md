# F11 measurements: overhead, memory bound, disk use [host]

Implementation: `tools/ffn_observatory/measure_resources.py`. Tests: `tests/test_ffn_observatory_resources.py`.
Every number below is labelled `[host]`. There is no calculator attached, so nothing here is `[device]`.

## Result summary

| Quantity | CPU [host] | MPS [host] | Target / bound | Verdict |
|---|---|---|---|---|
| Overhead, observed in memory vs plain (median) | +78.8% | +72.6% | 20% initial goal | not met, reported (B006, D026) |
| Overhead, observed with run directory vs plain (median) | +194.8% | +57.5% | 20% initial goal | not met, reported |
| Peak RSS: observed minus plain | +7,471,104 B | +13,991,936 B | aggregate bound 934,128 B | `exceeded` (see note 1) |
| In-memory aggregate state vs schema bound | 934,128 B = 934,128 B | 934,128 B = 934,128 B | equal | `within_bound` (exact) |
| Run-directory disk | 966,280 B, 2 files | 966,280 B, 2 files | none | 86.01 B per observation row |
| Trace shards | null | null | none | not collected (trace_policy = off) |

Note 1. The schema bound covers the persisted aggregate state (neuron, bank, and layer counters). The peak process
RSS also contains per-batch working memory (activations, token tensors, batch deltas), the interpreter, torch, and the
model. The per-batch working memory is outside this bound, so the `exceeded` verdict is an honest result about
the bound's scope, not a measured leak. The aggregate state itself stays within its bound.

## Exact commands

Run from the worktree root (`/Users/ishaandixit/orca/workspaces/TIG1/ffx-f11-measure`).

1. Tokenized training-corpus input (D019, D020, D021):

```sh
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.prepare_stage3_chat_input \
  --conversations /Users/ishaandixit/TIG1/datasets/stage3_chat/train/chat_train.jsonl \
  --tokenizer /Users/ishaandixit/TIG1/datasets/stage3_tok_v1/tok_v1.model --max-seq-len 128 --overlong skip \
  --output build/ffn_observatory_f11/inputs/chat_train_tok.jsonl
```

Result: 211 conversations, 36 skipped as overlong, 175 written (`chat_train_tok.summary.json`, tokenizer SHA-256
`8e0a3190…c7485`). Input file SHA-256 `194c77ea…95c1`.

2. Checkpoint: the bare state dict, derived from the training checkpoint (see deviation below).

3. The measurement, run under the heavy-compute lock:

```sh
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.measure_resources measure \
  --config train/configs/stage3_final.json \
  --checkpoint build/ffn_observatory_f11/inputs/student_best_bare_state_dict.pt \
  --input build/ffn_observatory_f11/inputs/chat_train_tok.jsonl \
  --input-provenance build/ffn_observatory_f11/inputs/chat_train_tok.summary.json \
  --work-directory build/ffn_observatory_f11/work --devices cpu,mps --repetitions 5 --batch-size 8 \
  --output-json build/ffn_observatory_f11/report.json --output-markdown build/ffn_observatory_f11/report.md
```

Exit code 0. Full JSON: `build/ffn_observatory_f11/report.json` (gitignored). Markdown:
`build/ffn_observatory_f11/report.md`. Checkpoint SHA-256 `6e3f43c4…7177`; config SHA-256 `d18bb2fc…01fc6`.

## Deviation: bare state dict (decision, for leader ratification)

`build/S3-T19b/student_best.pt` embeds a `config` whose keys differ from `train/configs/stage3_final.json` in one
key: `copy_operator_scalar` (explicit 1.5, from the model dataclass default; absent from the embedded dict). The loader
refuses any embedded-architecture difference (D024), so the file could not load as-is. Editing the explicit config
cannot resolve this, because the refusal compares the resolved explicit config with the embedded dict.

I wrote `build/ffn_observatory_f11/inputs/student_best_bare_state_dict.pt` containing only its `model_state_dict`. I
verified that all 144 tensors are `torch.equal` to the original. The original file's SHA-256 is
`2d441a07…c602`; the bare file's is `6e3f43c4…7177`. The only explicit-vs-embedded difference is
`copy_operator_scalar`, and no code in the repository sets that value anywhere other than the dataclass default
(`train/stage3_model.py:407`). The weights are identical. The architecture guard was not weakened: `runner.py` is
unchanged. The leader should decide whether to ratify this, or to approve a runner change that treats keys absent from
the embedded config as defaulted.

## Machine [host]

Apple M4 (`arm64`), 16 GiB unified memory (`hw.memsize` 17,179,869,184), macOS 26.5.2 (`Darwin 25.5.0`),
Python 3.15.2, torch 2.15.0, numpy 2.5.4, MPS available. Batch size 8, 175 input rows, 11,234 observation rows
(sum of token-ID lengths, as the collector counts them).

## Overhead: repetition values (seconds, warm-up excluded)

Each condition ran once as an untimed warm-up and then 5 timed repetitions. Medians are the reported statistic.
`observed_with_run_directory` subtracts the median model-load time (measured separately, 5 loads per child), because
`collect_stage3_run` loads the model itself. The values including load are in `report.json`.

| Device | Condition | median | min | max | IQR | repetitions | overhead vs plain |
|---|---|---|---|---|---|---|---|
| CPU | plain | 0.8552 | 0.7981 | 0.9696 | 0.1015 | 0.9218, 0.8552, 0.7981, 0.8204, 0.9696 | baseline |
| CPU | observed_in_memory | 1.5292 | 1.4044 | 1.6002 | 0.0999 | 1.5350, 1.4351, 1.4044, 1.5292, 1.6002 | +78.8% |
| CPU | observed_with_run_directory | 2.5207 | 2.4481 | 2.5936 | 0.0456 | 2.5936, 2.4862, 2.4481, 2.5318, 2.5207 | +194.8% |
| MPS | plain | 2.3380 | 2.2545 | 2.5821 | 0.1557 | 2.3380, 2.2545, 2.5821, 2.4417, 2.2860 | baseline |
| MPS | observed_in_memory | 4.0360 | 3.9864 | 4.1062 | 0.0925 | 3.9894, 4.0820, 3.9864, 4.1062, 4.0360 | +72.6% |
| MPS | observed_with_run_directory | 3.6821 | 3.6328 | 3.7563 | 0.0923 | 3.7287, 3.6821, 3.7563, 3.6328, 3.6364 | +57.5% |

Observations, not hidden:
- The overhead target of 20% is not met on either device, under any condition. This matches B006 and D026. The
  collector is not optimized here, as the task requires.
- On MPS, the run-directory condition came out faster than the in-memory condition (3.68 s vs 4.04 s). I did not
  investigate the cause, and it may reflect run ordering or thermal state on a shared machine. Its 57.5% overhead is
  therefore not a clean cost of disk writes, and it should not be read as the cost of writing to disk.
- The run-directory condition includes fixed per-run costs that `collect_stage3_run` pays once per run: manifest
  creation, the git subprocess calls, input hashing, and SQLite schema creation. These are not separated out, so the
  run-directory overhead is an upper estimate of the per-observation cost.

## Memory [host]

| Device | plain peak RSS | observed peak RSS | observed minus plain | aggregate bound | allowed (bound + plain baseline) | classification |
|---|---|---|---|---|---|---|
| CPU | 394,412,032 B | 401,883,136 B | 7,471,104 B | 934,128 B | 395,346,160 B | `exceeded` (peak) |
| MPS | 465,141,760 B | 479,133,696 B | 13,991,936 B | 934,128 B | 466,075,888 B | `exceeded` (peak) |

Peak RSS is `ru_maxrss` from separate child processes, one per condition, so the plain baseline is not contaminated
by the observed run. On macOS `ru_maxrss` is in bytes.

In-memory aggregate state (the arrays `read_bank_accumulator` loads, plus scalar counters) measured 934,128 B on both
devices. This equals the schema bound exactly, so the classification is `within_bound`.

Bound arithmetic, checked by hand against the real run: 6,144 neurons × 8 B × (13 base columns + 6 optional stage
counters) = 933,888 B; plus 24 banks × 8 B = 192 B; plus 6 layers × 8 B = 48 B; total 934,128 B. The spec's
illustrative figure (section 7, 160 B per neuron) gives 6,144 × 160 = 983,040 B. The implemented schema gives 152 B
per neuron plus the per-bank and per-layer scalars.

## Disk [host]

Run directory of one `observed_with_run_directory` run (CPU, final repetition):

| File category | Files | Bytes |
|---|---|---|
| aggregate_database (`stats.sqlite`) | 1 | 962,560 |
| manifest_json (`manifest.json`) | 1 | 3,720 |
| writer_lock | 0 | (removed on completion) |
| trace_shards | null | null (not collected: collector trace_policy = off) |
| **Total** | 2 | **966,280** |

Bytes per observation row: 966,280 / 11,234 = 86.01. The aggregate database does not grow with observations once every
neuron has a row, so this per-observation figure falls as more observations are collected. The MPS run directory has
identical sizes. Trace bytes are reported as null, not 0, because the collector writes no trace shards in this build.

The disk-accounting function is checked in tests against an independent `os.walk` sum.

## Scope and limitations

- Every value is `[host]`. None is `[device]`, and nothing here says anything runs on the calculator.
- The memory check compares process peak against a state bound, which is a stricter test than the bound was designed
  for. The `exceeded` result is reported as is.
- A single real checkpoint and a single 175-row training-corpus input were measured, under the lock, with 5 timed
  repetitions. No eval split was read (D019).
- The MPS in-memory vs run-directory ordering anomaly is unexplained (above).
- The validator (`validate_trained_checkpoint.py`) was not changed in this task.

## State coverage (spec section 18)

Existing states used: Run (create, completed), Input (valid, read with provenance), Observation batch (committed),
Storage (available), Worker/job (child process succeeded or failed), Environment (CPU available-verified;
MPS available-verified, or absent and reported as unavailable), Resource budget (below-limit / exceeded classification
from the bound), Trace coverage (disabled).

New transitions introduced, with the tests that exercise them:

```json
[
  {
    "entity": "Resource budget",
    "transition": "measurement: (unmeasured) -> exceeded | within_bound | unknown",
    "trigger": "measure_resources.classify_against_bound / build_device_section",
    "guard": "unknown if the measured value or the bound is missing (None); exceeded if measured > bound; equality is within_bound",
    "durable_side_effects": "classification written to the F11 report JSON only",
    "retry_idempotency": "pure function of the measured inputs; re-running recomputes",
    "cancellation_timeout": "none",
    "recovery": "not applicable; the report is regenerated by a new run",
    "user_visible": "memory classification in report.json and the markdown table",
    "tests": [
      "tests/test_ffn_observatory_resources.py::test_bound_classification_exceeded_within_and_unknown_are_distinct",
      "tests/test_ffn_observatory_resources.py::test_bound_one_byte_below_measured_state_is_classified_exceeded"
    ],
    "features": ["F11"]
  },
  {
    "entity": "Environment",
    "transition": "mps: (available-untested) -> unavailable (null sections, not zeros)",
    "trigger": "measure measure command when torch.backends.mps.is_available() is False",
    "guard": "MPS requested and not available",
    "durable_side_effects": "device section written with status unavailable and every measured field null",
    "retry_idempotency": "repeat run yields the same section",
    "cancellation_timeout": "none",
    "recovery": "not applicable",
    "user_visible": "status unavailable with reason in report.json and markdown",
    "tests": ["tests/test_ffn_observatory_resources.py::test_unavailable_device_section_has_null_values_not_zeros"],
    "features": ["F11"]
  },
  {
    "entity": "Worker/job",
    "transition": "measurement child: (queued) -> running -> succeeded | failed",
    "trigger": "measure parent launches one child process per condition and device",
    "guard": "child exit code 0 and a parseable JSON last line; otherwise the parent raises with stderr",
    "durable_side_effects": "child run directories under work-directory/runs/<device>/session_<pid>_<ns>/",
    "retry_idempotency": "unique session folder per child; collect_stage3_run refuses existing run directories",
    "cancellation_timeout": "none beyond the OS process",
    "recovery": "a failed child aborts the whole measurement; no partial report is written",
    "user_visible": "non-zero exit with the child stderr tail",
    "tests": ["tests/test_ffn_observatory_resources.py::test_cli_measure_on_cpu_writes_labelled_report_with_null_mps"],
    "features": ["F11"]
  }
]
```

## Heavy-lock use

Lock directory `~/.ffn_observatory_swarm/heavy.lock`. The first attempt recorded a short-lived shell PID, and the leader
removed it as stale; I re-took it with the PID of the running Python process and released it on exit.

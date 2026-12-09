# FFN Observatory validation

Working tree: `/Users/ishaandixit/TIG1/.worktrees/ffn-observatory`, branch `task/FFN-observatory`.
Environment: macOS 26.5.2, 16 GB, Apple MPS available. Python 3.11+ venv with torch 2.15.0, numpy 2.5.4, pytest 9.2.0.

Labels: `[host]` = PyTorch host execution (fake-quantized float, not integer, not emulator, not device).
"Random-weight smoke" = random initialization of the real architecture; it validates plumbing, not a model.
"Trained-checkpoint" = the owner's existing S3-T19b file, read explicitly, not selected by the tool.

## Checks and exit statuses
| Check | Command | Result |
| --- | --- | --- |
| FFN suite | `.venv/bin/python -m pytest -q tests/test_ffn_observatory_*.py` | 71 passed, 0 failed |
| Repository fast gate | `make -C tests fast` | exit 0; 354 passed, 26 deselected (emulator-marked) |
| Repo-wide lint | `.venv/bin/ruff check .` | All checks passed |

## Trained-checkpoint workflow (the primary validation)
Checkpoint: `build/S3-T19b/student_best.pt` (17,671,565 bytes; sha256 `2d441a07…`; training wrapper with
`model_state_dict`, arm `distilled_stage3_final`, iteration 1500; embedded architecture equals
`train/configs/stage3_final.json` exactly). Config: `train/configs/stage3_final.json`.
Input: `datasets/stage3_chat/train/chat_train.jsonl` (211 conversations), encoded with the project's own encoder and
tok_v1 tokenizer by `tools/ffn_observatory/prepare_stage3_chat_input.py`. Result: 175 written, 36 skipped as longer
than the 128-token window (never truncated), 0 skipped for lacking bot tokens. Summary:
`build/ffn_observatory/inputs/chat_train_tok.summary.json`. Input sha256 `194c77ea…`, tokenizer sha256 `8e0a3190…`.

Note on data: these are training-corpus rows, not the protected 150-row arithmetic evaluation or the development eval
files. No evaluation metric is computed or claimed here.

| Step | Device | Outcome |
| --- | --- | --- |
| collect | cpu | completed; 11 committed batches; 11,234 observation rows; 6,144 routed neurons, 0 anchors |
| collect | mps | completed; 11 committed batches; 11,234 observation rows |
| verify | cpu and mps | status completed; 6,157 invariant checks each; 0 violations |
| validate (neutrality, recount, partition) | cpu | 11/11 batches bit-identical outputs and unchanged RNG; 24/24 banks match an independent NumPy recount exactly; routed partition holds in every batch; layer opportunities match; no unobserved banks |
| validate (neutrality, recount, partition) | mps | 11/11 batches neutral; 24/24 banks match the recount; partition holds; no unobserved banks |
| inspect | cpu | prints counts and denominators from the saved run without the model |
| export csv | cpu | 6,144 neuron rows plus header |

Cross-device comparison (a measurement, not a pass/fail gate): routing is identical (every bank's opportunity count
matches). Logits differ by up to 0.29 between devices, argmax agrees everywhere checked, and 162 of 6,144 neurons
have different activation counts, a total of 166 activations out of 2,156,928 (0.008%). The difference comes from
float32 arithmetic on the two backends being amplified by fake-quantization rounding. Counts are therefore exact
within a device and not interchangeable across devices. Each device is deterministic on repeated runs.

Overhead on the trained model (median of 3 after warm-up, full 175-sequence input, `[host]`):
- CPU: plain 0.685 s, observed 1.005 s, overhead 46.7%.
- MPS: plain 0.848 s, observed 1.633 s, overhead 92.5%.
This is above the spec's 20% initial target. The target is not a correctness gate, and this is reported as measured.
The dominant costs are CPU transfers of stage tensors and NumPy reductions per batch. An on-device reducer is the
documented optional optimization and needs its own equivalence tests. Not done in this release.

Reproduction (exact commands, run from the worktree root):
```sh
T=/Users/ishaandixit/TIG1; P=build/ffn_observatory/inputs/chat_train_tok.summary.json
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.prepare_stage3_chat_input \
  --conversations $T/datasets/stage3_chat/train/chat_train.jsonl --tokenizer $T/datasets/stage3_tok_v1/tok_v1.model \
  --overlong skip --output build/ffn_observatory/inputs/chat_train_tok.jsonl
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory collect --adapter stage3-sequence \
  --config $T/train/configs/stage3_final.json --checkpoint $T/build/S3-T19b/student_best.pt \
  --input build/ffn_observatory/inputs/chat_train_tok.jsonl --input-provenance $P \
  --output build/ffn_observatory/runs/trained_cpu --device cpu --batch-size 16
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory verify --run build/ffn_observatory/runs/trained_cpu
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.validate_trained_checkpoint --config $T/train/configs/stage3_final.json \
  --checkpoint $T/build/S3-T19b/student_best.pt --input build/ffn_observatory/inputs/chat_train_tok.jsonl \
  --run build/ffn_observatory/runs/trained_cpu --device cpu --other-run build/ffn_observatory/runs/trained_mps
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory export --run build/ffn_observatory/runs/trained_cpu --format csv --output build/ffn_observatory/runs/trained_cpu.csv
```
The MPS run is the same command with `--device mps` and `trained_mps`.

## Random-weight smoke (plumbing only, not a model result)
- Real architecture (`stage3_final`), random weights, 6 samples, 87 tokens: 6,144 routed neurons; routed partition
  15 + 23 + 29 + 20 = 87 for layer 3; CPU and MPS integer counts were identical for that one run. That is not a general
  guarantee, as the trained-checkpoint results above show.
- Tiny-architecture overhead measured earlier was 21.9% (batch 3 × 14 tokens, n=7). It is superseded by the trained
  measurements above.

## Synthetic fixtures (hand-computed expected values)
- Two sequences × three positions, three routed experts (one never routed), a padded row routed to a computed expert,
  sentinel values on rows that must not count, selected-zero slots, and an anchor bank. All expected values were
  written before running (`tests/test_ffn_observatory_fixture.py`).
- Quantization counters (boundary, saturation, quantization-to-zero, masked) on a hand-computed 4-row fixture.
- Chan merge: arbitrary and reordered splits give identical integer counts and numerically equal moments.

## Failure, rollback, retry, and recovery (through the real runner)
- Forward exception on the second batch: batch one stays committed, batch two is absent, manifest status `failed`,
  `failed_batches=1`, observers detached, `verify` reports 0 violations.
- KeyboardInterrupt inside the forward: status `aborted`, consistent aggregates.
- Restart with `parent_run`: a new directory, `parent_run` recorded, parent unchanged; completed parents refused.
- Dead writer (writer.lock pid not alive): reconciles to `interrupted`, lock removed; a live writer stays `running`.
- Verifier detects a corrupted routed partition and an activation count above the finite count.
- A failed CSV export leaves neither the output nor the temp file.

## Persistence and input integrity
- Input and checkpoint are read once; the recorded sha256 is of the bytes that were parsed (test: manifest hash equals
  file hash).
- Real dtype recorded (`float32`). Duplicate batches ignored by payload checksum; conflicting payloads refused.
- Stage capabilities cannot change within a run (test).
- Empty input, duplicate IDs, out-of-vocabulary tokens, over-length sequences, and unknown config keys are refused
  before any run directory is created.

## Environment coverage
| Coverage | Status |
| --- | --- |
| Host CPU | exercised: all tests, trained checkpoint, validation |
| Apple MPS | exercised: parity test, trained checkpoint collect and validation |
| Browser/WebGL | not applicable (no viewer exists yet) |
| CEmu / device | not exercised; out of scope for this feature set |
| Integer inference | not implemented (blocker B003) |

## Limitations of this validation
- The trained checkpoint is used as an explicit input; the tool does not verify its training provenance.
- Results describe one checkpoint on one 175-sequence training-corpus input. No evaluation metric or research
  claim follows from them.
- Memory bound and on-disk footprint were not measured. Only one overhead measurement exists.
- MPS and CPU counts differ slightly as described above; cross-device comparisons must be labelled as such.

## Swarm baseline (2026-11-12, worktree `ffn-swarm-leader`, branch `integrate/ffn-observatory` at 7a44243)
- Command: `PATH=$PWD/.venv/bin:$PATH make -C tests fast`
- Before the environment links of D029: 4 failed (missing `model` module, `convbin`, and `build/P5-T01.1` inputs), exit 2.
- After D029 links: `706 passed, 22 skipped, 26 deselected, 1 xfailed`, exit 0. Ruff: all checks passed.

## Finish-swarm baseline (2026-11-13, worktree `Finish-Project`, branch `Finish-Project` fast-forwarded to `integrate/ffn-observatory` 71b4288)
- Command: `PATH=/Users/ishaandixit/TIG1/.venv/bin:$PATH make -C tests fast` (D029 links in place)
- Result `[host]`: `951 passed, 14 skipped, 26 deselected, 1 xfailed in 22.39s`, exit 0. Ruff: all checks passed.

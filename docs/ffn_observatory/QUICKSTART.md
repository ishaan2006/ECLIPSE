# FFN Observatory quickstart (host, Stage 3 sequence adapter)

Run every command from the repository root, with the repository virtual environment (`.venv`). Requires PyTorch,
NumPy, and pytest (already in `requirements.txt`). No web packages are needed. Results are labelled `[host]`.
There is no calculator path in this guide.

Reference documents:

- `SCHEMA_REFERENCE.md`: every persisted file, table, column and manifest key, with units, null semantics and the
  version and migration policy.
- `PRIVACY_AND_STORAGE.md`: what is stored and where, what text is not persisted, the protected-split policy, disk
  growth, and deletion.
- `TROUBLESHOOTING.md`: missing assets, port in use, devices, schema mismatch, interrupted runs and read-only storage.

Two walkthroughs follow:

- **Offline walkthrough (section A).** Needs no checkpoint and no corpus. A deterministic fixture model is built by
  a documented command. Every fenced block marked `sh quickstart-offline` is extracted and executed, in order, by
  `tests/test_ffn_observatory_quickstart.py`. If a documented command stops working, that test fails.
- **Real-checkpoint walkthrough (section B).** Uses the Stage 3 checkpoint and corpus named in section B. Its blocks
  are marked `sh quickstart-real` and are not run by the test. They were run once by hand; see
  `docs/ffn_observatory/TROUBLESHOOTING.md` if a step fails.

Output root: the walkthrough writes under `OUT_ROOT`, which defaults to `build/ffn_observatory/quickstart-offline`.
Set `OUT_ROOT` in the environment to use another location. The output root must not already contain a fixture or run;
each block checks this and stops with a message if it does not.

---------------------------------------------------------------------------------------------------

## A. Offline walkthrough (no checkpoint)

### A1. Environment check
```sh quickstart-offline
# step: environment check
# expect: env ok
set -euo pipefail
OUT_ROOT="${OUT_ROOT:-build/ffn_observatory/quickstart-offline}"
if [ -e "$OUT_ROOT/fixture" ] || [ -e "$OUT_ROOT/run-a" ]; then
  echo "output root $OUT_ROOT is not clean; see TROUBLESHOOTING.md (interrupted or repeated run)"
  exit 1
fi
PYTHONPATH=$PWD .venv/bin/python -c "import numpy, torch, pytest; print('env ok torch', torch.__version__, 'numpy', numpy.__version__)"
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory --help > /dev/null
echo "cli ok"
```

### A2. Build the offline fixture (tiny seeded model; not a trained model)
```sh quickstart-offline
# step: offline fixture
# expect: fixture ready label=[host]
set -euo pipefail
OUT_ROOT="${OUT_ROOT:-build/ffn_observatory/quickstart-offline}"
mkdir -p "$OUT_ROOT"
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.quickstart_fixture --output-directory "$OUT_ROOT/fixture"
```

### A3. Collect run A
```sh quickstart-offline
# step: collect run A
# expect: status=completed committed_batches=2
set -euo pipefail
OUT_ROOT="${OUT_ROOT:-build/ffn_observatory/quickstart-offline}"
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory collect \
  --adapter stage3-sequence \
  --config "$OUT_ROOT/fixture/config.json" \
  --checkpoint "$OUT_ROOT/fixture/state_a.pt" \
  --input "$OUT_ROOT/fixture/records.jsonl" \
  --input-provenance "$OUT_ROOT/fixture/input_provenance.json" \
  --output "$OUT_ROOT/run-a" \
  --device cpu --epsilon 0 --batch-size 2
```

### A4. Persist check (the run is on disk and marked completed)
```sh quickstart-offline
# step: persist check
# expect: persisted status completed label [host]
set -euo pipefail
OUT_ROOT="${OUT_ROOT:-build/ffn_observatory/quickstart-offline}"
test -s "$OUT_ROOT/run-a/manifest.json"
test -s "$OUT_ROOT/run-a/stats.sqlite"
PYTHONPATH=$PWD .venv/bin/python -c "
import json, sys
manifest = json.load(open(sys.argv[1], encoding='utf-8'))
assert manifest['status'] == 'completed', manifest['status']
print('persisted status', manifest['status'], 'label', manifest['result_label'])
" "$OUT_ROOT/run-a/manifest.json"
```

### A5. Verify (read-only invariant check)
```sh quickstart-offline
# step: verify run A
# expect: violations=0
set -euo pipefail
OUT_ROOT="${OUT_ROOT:-build/ffn_observatory/quickstart-offline}"
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory verify --run "$OUT_ROOT/run-a"
```

### A6. Inspect one bank (no model needed)
```sh quickstart-offline
# step: inspect one bank
# expect: bank=layer:0/routed:0
set -euo pipefail
OUT_ROOT="${OUT_ROOT:-build/ffn_observatory/quickstart-offline}"
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory inspect \
  --run "$OUT_ROOT/run-a" --bank layer:0/routed:0 --limit 4
```

### A7. Serve: start, query one endpoint, stop
```sh quickstart-offline
# step: serve, query, stop
# expect: "status": "ok"
# expect: server stopped
set -euo pipefail
OUT_ROOT="${OUT_ROOT:-build/ffn_observatory/quickstart-offline}"
PORT="${PORT:-8765}"
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory serve --run "$OUT_ROOT/run-a" --port "$PORT" \
  > "$OUT_ROOT/serve-a.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true' EXIT
curl --silent --show-error --fail --retry 20 --retry-connrefused --retry-delay 1 \
  "http://127.0.0.1:$PORT/api/health"
echo
kill "$SERVER_PID"
wait "$SERVER_PID" 2>/dev/null || true
if curl --silent --max-time 2 "http://127.0.0.1:$PORT/api/health" > /dev/null; then
  echo "server still answering after stop"
  exit 1
fi
echo "server stopped"
```

### A8. Collect run B (second seeded checkpoint, for comparison)
```sh quickstart-offline
# step: collect run B
# expect: status=completed committed_batches=2
set -euo pipefail
OUT_ROOT="${OUT_ROOT:-build/ffn_observatory/quickstart-offline}"
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory collect \
  --adapter stage3-sequence \
  --config "$OUT_ROOT/fixture/config.json" \
  --checkpoint "$OUT_ROOT/fixture/state_b.pt" \
  --input "$OUT_ROOT/fixture/records.jsonl" \
  --input-provenance "$OUT_ROOT/fixture/input_provenance.json" \
  --output "$OUT_ROOT/run-b" \
  --device cpu --epsilon 0 --batch-size 2
```

### A9. Compare the two runs
```sh quickstart-offline
# step: compare run A and run B
# expect: compared left=
# expect: compatible=True
set -euo pipefail
OUT_ROOT="${OUT_ROOT:-build/ffn_observatory/quickstart-offline}"
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory compare \
  --left "$OUT_ROOT/run-a" --right "$OUT_ROOT/run-b"
```

### A10. Export every neuron to CSV
```sh quickstart-offline
# step: export CSV
# expect: exported rows=56 format=csv
set -euo pipefail
OUT_ROOT="${OUT_ROOT:-build/ffn_observatory/quickstart-offline}"
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory export \
  --run "$OUT_ROOT/run-a" --format csv --output "$OUT_ROOT/neurons-a.csv"
```

### A11. Bundle run A as a reopenable investigation bundle
```sh quickstart-offline
# step: bundle create, validate, unpack
# expect: bundle created type=reopenable
# expect: bundle valid type=reopenable assets=2
# expect: bundle unpacked
set -euo pipefail
OUT_ROOT="${OUT_ROOT:-build/ffn_observatory/quickstart-offline}"
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory bundle create \
  --run "$OUT_ROOT/run-a" --output "$OUT_ROOT/bundle-a.zip"
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory bundle validate --bundle "$OUT_ROOT/bundle-a.zip"
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory bundle unpack \
  --bundle "$OUT_ROOT/bundle-a.zip" --destination "$OUT_ROOT/reopened-a"
```

### A12. Reopen the bundle and verify the reopened run
```sh quickstart-offline
# step: verify after reopen
# expect: status=completed label=[host]
# expect: violations=0
set -euo pipefail
OUT_ROOT="${OUT_ROOT:-build/ffn_observatory/quickstart-offline}"
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory verify --run "$OUT_ROOT/reopened-a/run"
```

---------------------------------------------------------------------------------------------------

## B. Real-checkpoint walkthrough (Stage 3 checkpoint and corpus)

Inputs (all relative to the repository root; the checkpoint and datasets are gitignored and must already exist):

- Config: `train/configs/stage3_final.json` (a wrapper with a nested `config` object).
- Checkpoint: `build/S3-T19b/student_best.pt` (override with `CHECKPOINT=/path/to/state.pt`).
- Tokenizer: `datasets/stage3_tok_v1/tok_v1.model`.
- Training-corpus rows: `datasets/stage3_chat/train/chat_train.jsonl`.

Token-ID provenance is required. The preparation step below writes a summary with `tokenizer_sha256`, and `collect`
reads it through `--input-provenance`.

### B1. Prepare tokenized input with the project encoder
```sh quickstart-real
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.prepare_stage3_chat_input \
  --conversations datasets/stage3_chat/train/chat_train.jsonl --tokenizer datasets/stage3_tok_v1/tok_v1.model \
  --overlong skip --output build/ffn_observatory/inputs/chat_train_tok.jsonl
```

### B2. Collect on the real checkpoint
```sh quickstart-real
CHECKPOINT="${CHECKPOINT:-build/S3-T19b/student_best.pt}"
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory collect \
  --adapter stage3-sequence \
  --config train/configs/stage3_final.json \
  --checkpoint "$CHECKPOINT" \
  --input build/ffn_observatory/inputs/chat_train_tok.jsonl \
  --input-provenance build/ffn_observatory/inputs/chat_train_tok.summary.json \
  --output build/ffn_observatory/real-run \
  --device cpu --epsilon 0 --batch-size 8
```
The output directory must not exist. A failed run keeps its committed batches and is marked `failed` (or `aborted` on
Ctrl-C). Restart as a new run with `--parent-run build/ffn_observatory/<failed run>`. `--device mps` works on Apple
Silicon; MPS and CPU counts can differ slightly (VALIDATION.md).

### B3. Verify, inspect, export
```sh quickstart-real
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory verify --run build/ffn_observatory/real-run
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory inspect \
  --run build/ffn_observatory/real-run --bank layer:2/routed:1 --limit 32
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory export \
  --run build/ffn_observatory/real-run --format csv --output build/ffn_observatory/real-run/neurons.csv
```
Inspect columns: activation count, conditional rate (over bank opportunities), global rate (over layer opportunities),
finite count, zeros. "not observed" means the denominator is zero, never 0%. Empty CSV cells mean unavailable (for
example quantization counters without quantization), not zero.

### B4. Bundle and reopen
```sh quickstart-real
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory bundle create \
  --run build/ffn_observatory/real-run --output build/ffn_observatory/real-bundle.zip
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory bundle validate --bundle build/ffn_observatory/real-bundle.zip
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory bundle unpack \
  --bundle build/ffn_observatory/real-bundle.zip --destination build/ffn_observatory/real-reopened
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory verify --run build/ffn_observatory/real-reopened/run
```

---------------------------------------------------------------------------------------------------

## Command reference (summary)

| Command | Purpose | Reads | Writes |
| --- | --- | --- | --- |
| `collect` | run a checkpoint over explicit inputs, save aggregates | config, checkpoint, input, provenance | a new run directory |
| `verify` | check persisted invariants (exit 1 on any `VIOLATION:`) | a run | nothing (never repairs) |
| `inspect` | print one bank's neurons | a run | nothing |
| `export --format csv` | every neuron of every bank | a run | a new CSV file |
| `serve` | read-only HTTP API over saved runs (`/api/health`, `/api/runs`) | runs | nothing |
| `compare` | bank-by-bank comparison of two runs | two runs | nothing (JSON-like summary printed) |
| `bundle create / validate / unpack` | investigation bundle; unpack refuses existing destinations | a run / a bundle | a new bundle / directory |
| `quickstart_fixture` (module) | offline seeded fixture for the walkthrough | nothing | a new fixture directory |

Exit status: 0 success; 1 from `verify` when violations exist; 2 for validation or runtime errors (message on stderr).

## Tests
```sh
.venv/bin/python -m pytest -q tests/test_ffn_observatory_*.py
make -C tests fast
```
`tests/test_ffn_observatory_quickstart.py` runs section A (offline walkthrough) as written here.

## Limits (read before interpreting a run)
- Counts describe the explicit checkpoint and input you supplied. The tool does not choose checkpoints.
- Activity means the value entering the down projection is finite and above epsilon, after masking and quantization.
- Routed opportunities count only valid, observed rows routed to that expert. Padding and unrouted computed rows are excluded.
- The offline fixture's weights are random by design. Its numbers test plumbing and never describe model quality.
- Not covered by this guide: the browser viewer, trace sampling, Stage 2 and integer adapters, and research experiments.
- Overhead on the trained model is 46.7% (CPU) and 92.5% (MPS), above the 20% initial target (VALIDATION.md).
- Labels: every number in this guide's outputs is `[host]`. Nothing here runs on a calculator.

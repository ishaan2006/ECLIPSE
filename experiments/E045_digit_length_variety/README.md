# E045 varied digit-length arithmetic [host]

Hypothesis committed in `5440f65` before generation. Status: blocked on MPS availability.
No E045 pointer-copy collision exists in this worktree's tracked experiment paths, so the ID is retained.

Reproduce from this worktree with its existing tokenizer, active training file and frozen checkpoint:

```sh
.venv/bin/python train/generate_digit_length_variety_chat.py
.venv/bin/python train/run_e045_digit_length_arms.py
make -C tests fast
```

The generator writes only gitignored `datasets/stage3_chat/digit_length/`. Its seed defaults to 20261113.
The runner uses training seed 20261112, frozen power-of-two shifts, masked chat CE, AdamW weight decay
0.04, batch 16, 600 steps per arm and cosine LR 3e-4 to 3e-5 after 10% warmup. Both arms start
from the same checkpoint, and the final step is scored. Only the fixed 133-row selection set is evaluated.
The runner requires MPS and enforces a total two-hour wall-clock alarm. Final arm checkpoints go to
`build/E045_digit_length_variety/`; an interrupted run must restart (no resume support).

`data_manifest.json` records reproducible data hashes; `configuration.json` records preflight and checkpoint
hash. `results.csv` currently contains preflight measurements only. No training dataset or weight is committed.

# E020 stories260K integer inference on the calculator (CEmu-standin-rom)

Question: how long does one stories260K forward pass (one token) take in program LLAMAI, in CEmu on the stand-in ROM?

Status: measured, prediction falsified (see conclusions.md). Label: CEmu-standin-rom. No device number.

Reproduce (from the repository root, with CEdev/bin on PATH and the stand-in ROM in eclipse_private/):

```text
make -C calc/infer_llama_stories260k          # builds bin/LLAMAI.8xp (needs build/P3-T05.4.3, build/P3-T05.4.4)
PYTHONPATH=$PWD .venv/bin/python experiments/E020_stories260k_inference/measure_forward_pass_ticks.py   # about 3 minutes, writes runs.json
.venv/bin/python experiments/E020_stories260k_inference/analysis.py   # writes results.csv, summary.md, figures/
```

Files: hypothesis.md (written first), configuration.json, measure_forward_pass_ticks.py, runs.json (raw entries),
results.csv, analysis.py, summary.md, figures/, conclusions.md.

The same program also checks correctness: tests/test_llama_forward_pass_in_cemu.py passes (32 greedy tokens bit-exact,
text bytes and hash equal the host decode).

# E018: straight-through estimator vs mirror-descent tanh quantization

Status: DONE (2026-11-10). Labels: [host-MPS]. Winner: straight-through estimator (lower hard-model validation loss, 0.114 nats).

Reproduce: arm (b) is in source/run_arms_after_e016.sh (--quantizer md_tanh --rotation none --iterations 4000). Arm (a) is E016 raw/none.jsonl.
Hypothesis: hypothesis.md (deviations recorded there). Results: results.csv, conclusions.md.

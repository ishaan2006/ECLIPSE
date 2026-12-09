# E017: distillation plus QAT vs QAT from scratch vs post-training quantization

Status: arms (a), (b) and (c) DONE (2026-11-10). Labels: [host-MPS].

Reproduce: driver source/run_arms_after_e016.sh (arms a and b run from it; arm c is E016 raw/none.jsonl).
Arm a: train/train_stage2_ternary_student.py --rotation none --iterations 0 (PTQ).
Arm b: --rotation none --initialization random --loss cross_entropy --peak-learning-rate 1e-3 --minimum-learning-rate 1e-4 --iterations 4000.
Hypothesis: hypothesis.md. Results: results.csv, conclusions.md.

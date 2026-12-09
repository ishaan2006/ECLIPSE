# E022: Stage 2 teacher (4.2M parameters, TinyStories, PyTorch MPS)

Status: DONE (2026-11-10). Labels: [host-MPS].

Reproduce:
```
.venv/bin/python train/train_stage2_teacher.py --iterations 30000 --batch-size 32 --eval-every 1000 \
  --checkpoint build/P4-T05/run30k/teacher.pt --log build/P4-T05/run30k/log.jsonl
cp build/P4-T05/run30k/log.jsonl experiments/E022_stage2_teacher_training/raw_log.jsonl
.venv/bin/python experiments/E022_stage2_teacher_training/source/sample_greedy_from_teacher.py
```
Results: results.csv (validation curve), samples.txt, conclusions.md. Hypothesis: hypothesis.md (committed before the run).
Teacher checkpoint (not committed): build/P4-T05/run30k/teacher.pt, final validation loss 1.3223 nats.

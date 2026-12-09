# X46 gold vs generated under teacher forcing

Status: DONE [host]. Question and prediction: hypothesis.md (committed before the run).
Reproduce from repo root: `PYTHONPATH=$PWD /Users/ishaandixit/TIG1/.venv/bin/python experiments/X46_gold_vs_generated_teacher_forcing/analysis.py`
Inputs: build/S3-T19b/student_best.pt, O1 raw records (pass/fail), 133 selection rows. Outputs: results.csv, summary.json.

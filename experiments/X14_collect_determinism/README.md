# X14 collect determinism

Status: ran.

Run commands (repository root, PYTHONPATH=$PWD, python from /Users/ishaandixit/TIG1/.venv):
1. python -m tools.ffn_observatory.research.hypothesis_cli stamp --repo . --hypothesis experiments/O1_selection_baseline/hypothesis.md --output build/x01/o1_stamp.json
2. python -m tools.ffn_observatory.research.selection_baseline --stamp build/x01/o1_stamp.json --hypothesis experiments/O1_selection_baseline/hypothesis.md --checkpoint build/S3-T19b/student_best.pt --output build/x01/baseline_repro --device mps   (reproduced 76/133 on both paths [host])
3. python -m tools.ffn_observatory.research.selection_collect_input --output build/x01/input
4. python -m tools.ffn_observatory collect --adapter stage3-sequence --config train/configs/stage3_final.json --checkpoint build/S3-T19b/student_best.pt --input build/x01/input/gold_reply.jsonl --input-provenance build/x01/input/input_provenance.json --output build/x01/run_mps_a --device mps
5. python experiments/X01_clamp_share/source/write_x_summaries.py

Input: gold_reply variant, 133 selection rows teacher-forced (5,601 token positions, no row cut). This is a teacher-forced
full-sequence forward pass, not generation. Checkpoint sha256 2d441a07eb1ec15a75eab6be0bc5d3a8251dc94171492f3986eeb5d5116cc602.
All numbers [host].

Result files: summary.json (extra runs: same command with --output build/x01/run_mps_b, and with --device cpu --output build/x01/run_cpu_a; then python -m tools.ffn_observatory.research.run_stats_report diff --run-a build/x01/run_mps_a --run-b build/x01/run_X)

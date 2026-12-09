# X13 copy-scalar 0 / 1.5 / 3

Question: how much accuracy does the copy boost carry on the 133 selection rows? Status: ran.

    python -m tools.ffn_observatory.research.hypothesis_cli stamp --repo . --hypothesis experiments/X13_copy_scalar_0_1p5_3/hypothesis.md --output experiments/X13_copy_scalar_0_1p5_3/stamp.json
    PYTHONPATH=$PWD python -m tools.ffn_observatory.research.e039_selection_run --stamp <stamp> --hypothesis <hypothesis> --checkpoint build/S3-T19b/student_best.pt --output experiments/X13_copy_scalar_0_1p5_3/scalar_<S> --copy-scalar <S>

The stamp must name the current HEAD, so it was committed only after the three runs. Results in `scalar_*/summary.json` and `records.jsonl`.

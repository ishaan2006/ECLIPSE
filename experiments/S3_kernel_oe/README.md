# Stage 3 kernel evolution

The source seed is `ec999eb`. Each run gives the same two production source files to OpenEvolve, with one kernel as the optimization target. Codex GPT-6.2-Sol supplies five mutations through the signed-in Codex CLI. The experiment builds and scores the mutations in fresh candidate directories.

Use the repository's CEdev, patched headless CEmu, OS 5.3 stand-in ROM and the first two Stage 3 weight AppVars from the local device bundle. From the repository root:

```sh
.venv/bin/python experiments/S3_kernel_oe/run.py 0
.venv/bin/python experiments/S3_kernel_oe/collect.py
```

The microbenchmarks time one pass over 32 dot products, 48 decode groups or 11 archive rows. Each candidate gets one warmup and 31 measured passes. The Python oracle provides the expected unsigned sums, decoded bytes, signed row accumulators and matrix shifts. A mismatch gives a score of zero. The score for an exact candidate is baseline median cycles divided by candidate median cycles.

The row fixture uses grouped INT4 weights across an archive chunk boundary and an ungrouped INT8 row. The standalone decode entry point is timed directly. At this source commit the grouped row path invokes the fused `s3_decode_dot_groups` function.

Per-iteration checkpoints, compiler output and emulator records are under `build/S3_kernel_oe/` in the worktree. These timings describe the microbenchmarks on [CEmu-standin-rom]. Whole-token latency and hardware behavior require separate measurements.

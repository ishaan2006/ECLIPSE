# S3-T15 Stage 3 integer operations

- Host verification: `tests/test_stage3_integer_ops.py`, 6 passed. Ruff passes on the reference, model modules and tests.
- `reference/stage3_integer_ops.py` implements Q0.8 minGRU blending, 128-row integer attention using the committed exp lookup, lowest-index top-1 routing, a 256-bin stable top-k mask, ReLU-squared expert projections, 32x32 class-factored logits, xorshift32 sampling, and a separate copy/generate choice.
- `train/stage3_model.py` provides float and fake-quantized minGRU, attention, routed expert MLP and class-factored head modules. The hand tests compare quantized inputs and weights to the integer reference with an absolute tolerance of one output code (one activation quantization step); this is a quality comparison, not calculator correctness evidence.
- The router tie, top-k tie, seeded sampler, attention average, expert projection and class-factored layout have explicit hand cases.

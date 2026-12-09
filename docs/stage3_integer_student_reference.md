# Stage 3 integer student reference

The S3-T19b checkpoint is a hybrid recurrent-attention MoE model with INT8
power-of-two weights, not the Stage 2 ternary architecture. Its separate exporter
is `compiler/export_stage3_student_into_eclipse_ir.py`; changing the Stage 2
ternary exporter would mix incompatible layouts. JSON metadata plus a four-byte-aligned
little-endian binary tensor blob are written to ignored `build/S3-T20/`.
Checkpoint/config/tokenizer SHA256 hashes are recorded in `golden/stage3/`.
Checkpoints and datasets are never copied into git.

Reproduce from the repository root (input paths are read only):

```sh
.venv/bin/python -m tools.verify_stage3_integer_student \
  --checkpoint /Users/ishaandixit/TIG1/build/S3-T19b/student_best.pt \
  --data-root /Users/ishaandixit/TIG1/datasets
make -C tests fast
```

## Integer contract

All forward arithmetic uses numpy int64 or Python integers. Float code is confined
to checkpoint export, table construction and quality reporting. Runtime reads the
exported tables; it never rebuilds them. Projection shifts add positive half before
an arithmetic right shift, including negative inputs (section 9.5). General
positive-denominator division uses the existing magnitude-based nearest division
helper, with ties away from zero. No C signed division is implied by that helper.

- Embeddings: signed INT8 Q4, promoted to residual Q8. Residuals must fit symmetric
  signed INT16 after each mixer and expert, otherwise inference fails.
- Linear weights: exact QAT INT8 codes in -127..127 and each module's actual shift.
  Input residuals are dynamically shifted to -127..127. INT8 dot products with
  at most 520 signed-int8 inputs fit signed 24 bits; UINT8 activations widen the conservative bound and observed accumulators are also checked.
- minGRU: sigmoid Q4 and tanh Q5 input indices clamp explicitly to -128..127.
  Byte gates and signed-byte candidates update signed-byte recurrent state using
  the shared denominator-255 rule. State is converted from units of 1/127 to Q8
  with multiplier 33026 / 2^14 and the section 9.5 shift rule.
- Attention: one 128-position causal KV cache, Q/K/V in signed INT8 Q6.
  Dot products have 64 terms, bounded by 1,048,576. Shift 11 gives Q4 softmax
  indices (includes sqrt(64) scaling). Max-subtracted deltas clamp to -128..0.
  Exp bytes sum to at most 32640; weighted value sums have magnitude <=4177920.
- Expert: lowest-index top-1 router; select top 32 from positive up-projection
  accumulators **before** squaring/rounding/byte saturation. Ties prefer lower
  indices. Squaring a signed-24-bit accumulator fits int64. Hidden Q6 values
  clamp to UINT8; the down-projection has at most 32 active columns, bounded by
  32*255*127 = 1036320, checked against signed 24 bits.
- RMSNorm: integer square root of the 256-element sum of residual squares
  (at most 256*32767^2); compute round(x * norm_Q8 * 16 / root). An all-zero
  residual fails. Norm weights are INT16 Q8; numerators fit int64.
- Output: full 32x32 class-plus-token additive logits, matching the trained
  model's global greedy argmax, with lowest-index ties. The copy gate adds up to
  Q8 384 to vocabulary tokens present through the current position.
- Logit fingerprints: FNV-1a32 over 1024 little-endian signed INT32 Q8 logits.
  Optional per-layer hashes cover little-endian INT32 residuals after each expert.
  Tokens beyond the 128-token context fail; reset state for each prompt.

Golden decoding is raw greedy generation capped at 32 tokens, stopping on `<end>`.
It deliberately does not inject `<calc>` results, so the fixture isolates the
neural forward pass. The existing runtime injection implementation remains a
separate component. Sampling, packing, calculator code and E044 are later work.

## Measured build validation

`golden/stage3/quality.json` records a fresh paired evaluation on the unchanged
45-conversation general/name-recall/calc eval, with the shared bot/result masks:
2822 scored tokens; integer loss 3.7899525662 nats `[host-int]`, frozen QAT loss
3.7819709654 nats `[host]`; relative increase 0.2110434%, below 5%. This is the
S3-T19b checkpoint, not the earlier E033 checkpoint; its higher absolute old-eval
loss is consistent with the existing E036 regression report. The separate
150-row arithmetic evaluation was not opened.

The three fixed prompts replayed twice with identical generated tokens and hashes.
Their output is legible but includes incorrect expressions (for example,
`6 times 8` produces `<calc>6*8*8</calc>`). Readability and integer-conversion
agreement do not establish correctness. No emulator/device or speed result is
claimed. E044 must run its own gate; these vectors provide its integer oracle.

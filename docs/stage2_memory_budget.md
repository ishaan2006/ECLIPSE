# Stage 2 student memory budget (P5-T01.1)

Model: `build/E016/none/student.pt` (E016 winner, no rotation), dim 256, 6 layers, 8 query heads, 2 KV heads
(head size 32, KV dimension 64), hidden 640, vocabulary 1024, tied embedding and output head.
Calculator context length: 128 positions (manifest, section 9 P5-T01).

Labels: all sizes are exact byte counts of the exported IR (`build/P5-T01.1/manifest.json`), computed on the host.
Nothing here is measured on the calculator.

## 1. Archive (flash), read in place with `ti_GetDataPtr`

| item | dtype and layout | bytes |
| --- | --- | --- |
| 42 ternary matrices (6 layers x wq, wk, wv, wo, w1, w2, w3) | 2-bit slots, 4 codes per byte | 983,040 |
| their group scales (group 128, Q8.8) | uint16 | 61,440 |
| token embedding (tied with output head) | int8 codes, [1024, 256] | 262,144 |
| embedding row scales | int32 Q16, [1024] | 4,096 |
| RMSNorm weights (2 per layer, plus final) | int16 Q12, 13 vectors of 256 | 6,656 |
| **archive total** | | **1,317,376** |
| RoPE cos and sin tables (128 positions x 16 pairs, int32 Q16) | generated on host, stored in archive | 16,384 |
| exp table (1024 int32 Q16 over [-16, 0]) and sigmoid table (1024 int32 Q16 over [-8, 8]) | as in Stage 1 | 8,192 |
| **archive total with tables** | | **1,341,952** |

Share of the 3 MiB archive: about 43 %. The Stage 1 tables were 9 KB in RAM; here they are archived.

### AppVar split (each AppVar at most 65,512 bytes)

- One AppVar per ternary matrix (weights then scales, both aligned to 4 bytes). Largest: w1 (40,960 + 2,560 = 43,520 bytes).
  42 AppVars.
- Embedding: 8 chunks of 128 rows (32,768 bytes of int8 codes plus 512 bytes of row scales each). 8 AppVars.
- All RMSNorm vectors (6,656 bytes) and the RoPE and exp/sigmoid tables: 1 AppVar each, 3 AppVars.
- Total: 53 AppVars. Name scheme (8 characters max): `ECSW00`..`ECSW41` (matrices), `ECSE0`..`ECSE7` (embedding),
  `ECSN` (norms), `ECSR` (RoPE), `ECST` (exp and sigmoid). Recorded in `docs/calculator_variable_names.md` when the
  packer is written (P5-T01.4).

## 2. RAM (data) at 128 positions

| item | count and type | bytes |
| --- | --- | --- |
| KV cache, int8 K and V | 6 layers x 128 positions x 64 (kv dim) x 2 (K, V) | 98,304 |
| KV steps, int32 Q16 per (layer, position, K or V); value = code x step | 6 x 128 x 2 x 4 | 6,144 |
| residual x, Q16 int32 | 256 | 1,024 |
| normalized input, int8 plus one int32 row scale | 256 + 4 | 260 |
| q (int32), k and v (int32) | 256 + 64 + 64 values | 1,536 |
| attention output (int32) | 256 | 1,024 |
| attention scores for one head (int32) | 128 | 512 |
| w1 and w3 outputs (int32), gate product | 3 x 640 | 7,680 |
| logits (int32 Q16) | 1024 | 4,096 |
| **data total at 128 positions** | | **120,580** |

Notes:
- The activation list reuses no buffers; a reuse plan would save about 2.5 KB (drop the separate w3 buffer).
- KV quantization: step = ceil(max |v| / 127) in Q16 units, so no code is clipped. An int16 Q8.8 step cannot represent
  small vectors, so the step is int32 Q16 (+3 KB versus the first draft).
- Accumulators are int64 in the reference (see `docs/stories260k_memory_budget.md`, open issue). The calculator keeps
  them in registers or a 64-bit scratch of 8 bytes, which is not counted above.
- Stack and code are not counted here. The program image lives in RAM (native programs are copied to RAM).

## 3. The 130 KB RAM target

Target (manifest, section 9 P5-T01): under 130 KB RAM = 133,120 bytes.

- Data at 128 positions: 120,580 bytes. Left for code and stack: 12,540 bytes.
- Data at 96 positions: 94,340 bytes (KV 73,728 + steps 4,608 + activations 16,004, since the scores buffer shrinks to 384 bytes). Left for code and stack: 38,780 bytes.

Decision (agent, recorded in DECISIONS.md): keep 128 positions as the design. The code and stack size is not known
until the program is compiled (P5-T01.3). If code plus stack exceeds 12,540 bytes, reduce the context to 96 positions
(the KV layout does not change) and report both numbers. Total user RAM on the calculator is about 154 KB (TI says
149 KB); the program must start only if the free-RAM check passes (fail fast with `os_MemChk`, name to be verified
in the v15 headers).

## 4. Quantization error of the integer forms (host, measured)

Source: `build/P5-T01.1/manifest.json`, measured with `compiler/export_ternary_student_into_eclipse_ir.py`.

| tensor | maximum error | note |
| --- | --- | --- |
| token embedding, int8 with Q16 row scale | 0.00128 absolute, 0.40 % of the row maximum | one step is 1/127 of the row maximum; the bound is half a step |
| each RMSNorm weight, int16 Q12 | 0.000122 absolute | half of 1/4096 = 0.000122 |

Validation loss on the fixed teacher batches (32 batches, CPU, `[host-CPU]`):

| model | validation loss (nats) |
| --- | --- |
| float scales (ternary codes times float group scales) | 1.530352 |
| Q8.8 group scales (the IR weights) | 1.534048 |
| Q8.8 group scales plus integer-form embedding and norms (all of the IR) | 1.534089 |

The integer forms cost 0.000041 nats over the Q8.8 model (0.003 %).

Design note: the row scale of the embedding is rounded UP (ceil). Rounding to nearest made the largest weight of some
rows round to code 128 and get clipped, which was caught by the round-trip test before the export ran.

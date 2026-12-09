# E035-OE Conclusions: Stage 3 256x256 Ternary Matmul Kernel (`[CEmu-ti84ce-os5.8.2]`)

Date: 2026-11-17

## Progression (all bit-exact `0/256` row mismatches against `T10GO`)

| Candidate | Author | Median 32kHz Ticks | Min / Max | Speedup vs Seed | Binary Bytes |
| --- | --- | ---: | --- | ---: | ---: |
| Seed ([initial_program.c](initial_program.c)) | E035 `MLT` baseline | `5,551` (~169.4 ms) | `5,551` / `5,552` | `1.0000×` | `2,437` |
| OpenEvolve iter 2 | `gpt-6.2-sol` | `1,434` (~43.8 ms) | `1,434` / `1,435` | `3.8710×` | `3,315` |
| OpenEvolve iter 1 | `gpt-6.2-sol` | `267` (~8.15 ms) | `267` / `268` | `20.7903×` | `3,119` |
| `agy` iter 1 (`SP` stream + `add ix, de`) | `agy` | `241` (~7.35 ms) | `239` / `241` | `23.0332×` | `3,102` |
| `agy` iter 2 (`SP` stream + `add hl, de`) | `agy` | `210` (~6.41 ms) | `208` / `211` | `26.4333×` | `3,064` |
| **Final ([best_256x256_kernel.c](best_256x256_kernel.c))** | **`agy` (iter 4)** | **`207` (~6.32 ms)** | `205` / `208` | **`26.8164×`** | **`3,092`** |

## Key Techniques

1. **Row sparsity + RAM pointer stream (`256×256` → `256×32`):** Each row in `T10W0`/`T10W1` has at most 32 non-zero ternary weights. `setup_kernel_weights()` pre-packs each row's `initial_sum` bias and 32 direct 24-bit pointers into `sparse_values[0..512]` (falling back to `MLT` if any row exceeds 32 nonzeros).
2. **Signless byte lookup table:** Once per `run_kernel()`, a 4×-unrolled `djnz`-free loop fills `sparse_values[0..255]` (`x ^ 128`) and `sparse_values[256..511]` (`~(x ^ 128)`), turning every `+1`/`-1` multiply into an unsigned byte load + `add hl, de`.
3. **Stack-pointer (`SP`) streaming + `HL` accumulator (`4` opcode bytes/term):** Under `di`/`ei`, `SP` walks `sparse_rows[]` directly so each of the 32 unrolled terms is just `pop bc; ld a,(bc); ld e,a; add hl,de` (4 bytes total, vs. 7 bytes with `ld bc,(ix+d)` and `add ix,de`).

## Hypothesis Check

- **Prediction 1** (`kern_mism == 0` and `kern_ticks < 5,551`): **CONFIRMED** (`207 < 5,551`, `0` mismatches).
- **Prediction 2** (`combined_score >= 1.50`): **CONFIRMED** (`26.8164× >= 1.50×`).
- **Prediction 3** (no `T10A`/`T10GO` pre-baking): **CONFIRMED** (`setup_kernel_weights()` reads only `weight_payload[0..1]`).

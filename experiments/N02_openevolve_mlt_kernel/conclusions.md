# N02 Conclusions: eZ80 MLT Dot-Product Kernel Optimization (`[CEmu-ti84ce-os5.8.2]`)

Date: 2026-11-17

## Progression (all bit-exact on 1,000 MNIST images, `logits_fnv1a32 == 1676068399`)

| Candidate | Author | Median Cycles | Min / Max | Speedup vs Seed | `obj_size_bytes` |
| --- | --- | ---: | --- | ---: | ---: |
| Seed ([initial_program.s](initial_program.s)) | E006 rung 3 | `2,859,950` | `2,859,950` / `2,859,950` | `1.0000×` | `824` |
| OpenEvolve iter 1–2 | `gpt-6.2-sol` | `1,386,498` | `1,386,304` / `1,386,498` | `2.0627×` | `1,700` |
| **Final ([best_dot_row_mlt.s](best_dot_row_mlt.s))** | **`agy` (continued)** | **`1,368,162`** | `1,367,968` / `1,368,162` | **`2.0904×`** | **`4,724`** |

## Key Techniques

1. **Direct `HL` accumulation (`add hl, bc`)**: Exploits `mlt bc`'s automatic upper-byte clear on eZ80, removing `ld hl, 0`, `ld l, c`, `ld h, b`, and `ex de, hl` per MAC.
2. **Zero-activation skipping**: Checks `ld a, (de); inc de; or a, a; jr z, 1f` before loading the weight byte or executing `mlt bc`, skipping ~75–80% of MNIST pixel/ReLU MACs.
3. **Full `N=64` and `N=256` unrolling**: Splits `N=64` (layers 2 & 3) and `N=256` (layer 1) into dedicated unrolled paths with zero `push af` / `pop af` or inner-loop branch overhead.

## Hypothesis Check

- **Prediction 1** (bit-exact faster kernel): **CONFIRMED** (`0/1000` mismatches, `1,368,162 < 2,859,950`).
- **Prediction 2** (`combined_score >= 1.35`): **CONFIRMED** (`2.0904× >= 1.35×`).
- **Prediction 3** (negative control / bit-exactness): **CONFIRMED**.

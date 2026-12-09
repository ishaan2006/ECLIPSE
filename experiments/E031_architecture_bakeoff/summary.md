# E031 Stage 3 architecture bake-off summary

- Device: `mps` (`[host]`)
- Iterations per arm: `250` (batch size `16`, seed `20261112`)
- Selected winner: **`hybrid`**

| Arm | Params `[host]` | Est. ticks/token `[ESTIMATE]` | Bot-token loss (nats) `[host]` | Story val loss (nats) `[host]` | Name recall `[host]` | `<end>` rate `[host]` | 4-gram rep rate `[host]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pure_attention` | 4,077,824 | 81,595.2 | 2.1365 | 4.4985 | 0.917 | 0.889 | 0.178 |
| `hybrid` | 4,405,504 | 107,040.2 | 1.6961 | 4.1286 | 0.917 | 0.889 | 0.111 |
| `pure_recurrent` | 4,471,040 | 112,129.2 | 1.6861 | 4.1051 | 0.917 | 1.000 | 0.000 |

# E038–E041 and R1 final summary

All measurements are `[host]` except the 20-prompt expert parity test and token-ID unit assertions, which are `[host-int]`. Old-eval loss is `not run` whenever no configuration qualified as a winner. The 150-row arithmetic eval was not loaded during E038 or E039.

| Experiment / variant | Outcome | Paired b | Paired c | Old 45-token eval loss | Changed codes / 4,405,760 |
|---|---|---:|---:|---:|---:|
| E038 measurement only | a triggered loop branch; c and d failed | N/A | N/A | Not run | N/A |
| E039 α=0.5, top layer 4, width 8 | Rejected: no selection gain | 0 | 0 | Not run | 1,770 (0.0402%) |
| E039 α=0.5, top layer 4, width 16 | Rejected: no selection gain | 0 | 0 | Not run | 3,489 (0.0792%) |
| E039 α=0.5, top layer 4, width 32 | Rejected: clamped code | Not scored | Not scored | Not run | 6,505 (0.1476%) |
| E039 α=1.0, top layer 4, width 8 | Rejected: no selection gain | 0 | 0 | Not run | 1,890 (0.0429%) |
| E039 α=1.0, top layer 4, width 16 | Rejected: no selection gain | 0 | 0 | Not run | 3,761 (0.0854%) |
| E039 α=1.0, top layer 4, width 32 | Rejected: clamped code | Not scored | Not scored | Not run | 7,318 (0.1661%) |
| E039 α=0.5, top layers 4+5, width 8 | Rejected: no selection gain | 0 | 0 | Not run | 3,576 (0.0812%) |
| E039 α=0.5, top layers 4+5, width 16 | Rejected: no selection gain | 0 | 0 | Not run | 6,945 (0.1576%) |
| E039 α=0.5, top layers 4+5, width 32 | Rejected: clamped code | Not scored | Not scored | Not run | 12,875 (0.2922%) |
| E039 α=1.0, top layers 4+5, width 8 | Rejected: no selection gain | 0 | 0 | Not run | 3,831 (0.0870%) |
| E039 α=1.0, top layers 4+5, width 16 | Rejected: no selection gain | 0 | 0 | Not run | 7,571 (0.1718%) |
| E039 α=1.0, top layers 4+5, width 32 | Rejected: clamped code | Not scored | Not scored | Not run | 14,674 (0.3331%) |
| R1 post-fix injected-mode census | Runtime fix retained; separate census only | N/A | N/A | Not run | N/A |

## Gates

- **Passed:** E038a counterfactual loop trigger (7/133 student repeats in `strip929` mode); E039 clamp-rejection rule; R1 exact token test `[host-int]` (`162` → `[985, 992, 983]`) and injected-mode census completion.
- **Failed:** E038c stable-and-concentrated digit direction; E038d `k>32` gain; E039 paired selection improvement and sign-test criteria.
- **Not run by design:** E040a (E038d failed), E040b (E039 not kept), and E041 (fewer than two edits passed alone). No winning configuration existed, so E039 did not open the 150-row arithmetic eval or old 45-token eval.

## Recommended next step

Design a separate pointer-style copy experiment for digits inside `<calc>`. E038e showed a 40.7 percentage-point lower layer-3 attention match rate on wrong versus right digit positions `[host]`. Do not combine it with this completed edit line.

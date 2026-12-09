# E039 loop-direction edit results

All sweep values are `[host]`, measured on the 133-row fixed selection split with the `strip929` injected generation mode. The test result is `[host-int]`. No training occurred.

## Loop-direction signal

The counterfactual selection census produced repeat `</calc>` positions on 7 rows and ordinary closing positions on 132 rows at each of the six layers `[host]`. Layer direction norms were 1.878, 4.137, 5.680, 6.309, 12.026, and 6.843 `[host]`; the top layer was layer 4, and the top two were layers 4 and 5. The script derived shortlist units from the repeated-close activations and the projected down-projection columns.

## Selection sweep

The sweep covered both alpha values (0.5 and 1.0), all three shortlist widths (8, 16, 32), and the top one or two layers. `results.csv` contains every configuration, paired outcome, loss, and changed-code count.

| Layers | Alpha | Width | b | c | b-c | One-sided p | Changed codes / 4,405,760 | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 0.5 | 8 | 0 | 0 | 0 | 1.0 | 1,770 (0.0402%) | scored |
| 4 | 0.5 | 16 | 0 | 0 | 0 | 1.0 | 3,489 (0.0792%) | scored |
| 4 | 0.5 | 32 | — | — | — | — | 6,505 (0.1476%) | rejected: clamp |
| 4 | 1.0 | 8 | 0 | 0 | 0 | 1.0 | 1,890 (0.0429%) | scored |
| 4 | 1.0 | 16 | 0 | 0 | 0 | 1.0 | 3,761 (0.0854%) | scored |
| 4 | 1.0 | 32 | — | — | — | — | 7,318 (0.1661%) | rejected: clamp |
| 4, 5 | 0.5 | 8 | 0 | 0 | 0 | 1.0 | 3,576 (0.0812%) | scored |
| 4, 5 | 0.5 | 16 | 0 | 0 | 0 | 1.0 | 6,945 (0.1576%) | scored |
| 4, 5 | 0.5 | 32 | — | — | — | — | 12,875 (0.2922%) | rejected: clamp |
| 4, 5 | 1.0 | 8 | 0 | 0 | 0 | 1.0 | 3,831 (0.0870%) | scored |
| 4, 5 | 1.0 | 16 | 0 | 0 | 0 | 1.0 | 7,571 (0.1718%) | scored |
| 4, 5 | 1.0 | 32 | — | — | — | — | 14,674 (0.3331%) | rejected: clamp |

The unchanged v2 baseline had 76 correct selection rows and 129 syntactically valid expressions `[host]`. Each code-safe candidate also had 76 correct and 129 syntactically valid rows. No edit met `b-c >= 5` or `p < 0.1`; the selection gate fails. The rejected configurations were not evaluated for quality.

## Final gates

| Gate | Criterion | Result |
|---|---|---|
| Paired selection benefit | `b-c >= 5` and one-sided sign test `p < 0.1` | **FAIL**: all eight code-safe configs had `b=0`, `c=0`, `p=1.0` |
| Frozen-shift quantization | Reject every config that clamps | **PASS**: all four clamping configs rejected |
| Old 45-token loss | `<= 3.858` | Not run: no winning configuration |
| Story validation loss | `<= 4.239` | Not run: no winning configuration |
| Arithmetic syntax | `>= 98%` | Not run on the 150-row eval: no winning configuration |
| Integer expert parity | 20 fixed prompts | **PASS** `[host-int]`, `tests/test_stage3_e039_integer_edit.py` |

No candidate qualified as a winner. Therefore no checkpoint was saved under `build/E039/`, and the 150-row arithmetic eval and old eval were not read. This rejects the loop-direction weight edit. E040a, E040b, and E041 gates do not pass.

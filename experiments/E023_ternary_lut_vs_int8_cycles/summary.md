# E023 summary (CEmu-standin-rom)

| Variant | Median ticks (32 kHz) | Median seconds | Mismatching outputs |
| --- | ---: | ---: | ---: |
| ternary LUT (S2LUTOP, plain C) | 74,275 | 2.2667 | 0 |
| INT8 zero-point MLT (ZPMLT, assembly) | 14,472 | 0.4417 | 0 |

LUT / MLT median ratio: 5.132 (prediction 1 threshold: 2).
Source: results.csv; figure: figures/layer_median_seconds.png.

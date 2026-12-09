# E004 summary ([CEmu-standin-rom], 31 samples per run, median of 3 runs)

| weights in | layer cycles (median) | min | max |
| --- | --- | --- | --- |
| RAM | 9628266 | 9628266 | 9628266 |
| VRAM | 9628266 | 9628266 | 9628266 |
| archived AppVar | 9710186 | 9710186 | 9710186 |

- VRAM minus RAM: 0 cycles (0.000 % of RAM).
- Archive minus RAM: 81920 cycles (0.851 % of RAM).
- E003 prediction for the archive penalty: 81920 cycles (5 cycles x 16384 weights). Measured/predicted = 1.000.
- RAM layer cost per weight: 587.7 cycles (mostly the 8-bit multiply call, E002).
- Output checksum identical in all three placements and all runs: 3151802368 (matches reference/dense_layer_int8_checksum.py).

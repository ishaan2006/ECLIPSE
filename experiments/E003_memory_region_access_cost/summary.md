# E003 summary ([CEmu-standin-rom], 31 samples per kernel, median of 3 runs; run-to-run spread 0 cycles)

Per access in cycles = (kernel median - index-only baseline median) / element count.
Columns: width_pattern_size. Read the caveats in conclusions.md before comparing across patterns.

| width_pattern_size | ram | vram | archive | archive minus ram |
| --- | --- | --- | --- | --- |
| 8_seq_s | 54.00 | 54.00 | 59.00 | 5.00 |
| 8_seq_L | 54.00 | 54.00 | 59.00 | 5.00 |
| 8_str_s | 126.26 | 126.26 | 131.26 | 5.00 |
| 8_str_L | 126.07 | 126.07 | 131.07 | 5.00 |
| 24_seq_s | 2.00 | 2.00 | 17.00 | 15.00 |
| 24_seq_L | 2.00 | 2.00 | 17.00 | 15.00 |
| 24_str_s | 90.02 | 90.02 | 105.03 | 15.01 |
| 24_str_L | 90.00 | 90.00 | 105.00 | 15.00 |

# E034 calculator lookup hypothesis

[host] Hypothesis: signed 24-bit power-of-two requantization plus byte activation lookups can match the host integer references exactly in CEmu. For representative requantization values and all 256 signed-byte table inputs, mismatch count will be 0. The implementation uses `long` only for the signed-24-bit intermediate and guards shifts to 0..23; lookup indices are `uint8_t(value + 128)`.

Falsifier: any nonzero mismatch count in CEmu, or a host-side vector where the defined nearest/ties-away result differs from the C result.

## Performance hypothesis for S3-T09.3

[host] Hypothesis: for the same 256 signed-24 accumulator inputs, 1,000 repetitions of the power-of-two path will take at least 10% fewer [CEmu-standin-rom] Timer2 CPU cycles than the S2MIX-style multiply-by-128 then shift path (ratio `shift_cycles / baseline_cycles <= 0.90`). A measured ratio above 0.90 falsifies the expected improvement; a ratio at or above 1.00 means the shift path is slower. Both paths will be output-checked before measurement.

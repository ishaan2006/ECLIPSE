# E024 P4-T11.3 hypothesis: budget-constrained selection with measured ticks and the corrected INT8 byte model

Written BEFORE the selection script runs (experiments/E024.../source/select_mix_with_measured_ticks.py).

Inputs that changed since the v1 selection (E024 results.csv, pass 19 and 20):
1. Cycle costs are measured, not the E023 ratio 5.13 for every shape. Ticks (CEmu-standin-rom medians, 31 runs):
   256x256 LUT 32884 / INT8 14457; 640x256 LUT 77803 / INT8 29104; 256x64 LUT 12368 / INT8 6802;
   256x640 LUT 74275 / INT8 30956. Matrix type to shape: wq, wo 256x256; wk, wv 256x64; w1, w3 256x640; w2 640x256.
2. Byte model. The measured INT8 kernel (I8ROWS) stores a uint32 Q24 row scale (4 bytes) and an int32 row sum of codes
   (4 bytes, needed for the zero-point correction), so an INT8 matrix costs N*M + 8*M bytes. The v1 model used 2*M.
   Byte budget left for INT8 extra bytes is 3,145,728 - 1,341,952 = 1,803,776 (v1 slack was only 6,400 bytes).

Predictions (each falsified by the stated number):
- P5: the corrected byte model lowers the INT8 MAC share of the best feasible mix below the v1 value 0.6167.
  Falsified if the share is 0.6167 or higher.
- P6: the measured-tick ratio (mix / fixed LUT, summed over the 42 matrices of one token, isolated layer calls)
  is between 0.60 and 0.80. Falsified outside that range. Below 1.0 means the mix beats the best fixed format that fits.
- P7: the selected set changes (count not equal to 28, or some matrix moved), so the E024 quality check must be
  rerun on the new set before any G4 claim. Falsified if the selected set is identical to the v1 set in both
  membership and count.

Confounds stated before the run:
- Sums of isolated layer calls are not whole-token times (attention, RoPE, softmax, KV cache are excluded and are
  the same for both choices). Labelled ESTIMATE in the results.
- The v1 selection used float ticks from a single shape; v2 uses measured ticks for all four shapes.
- Random-data shapes (A, B, C) time the same work; timing has no value-dependent branch (checked in the programs).

# E009 hypothesis: cost model accuracy on held-out dense INT8 networks (written before building or running)

Model under test: compiler/estimate_kernel_cycles.py, plain-C dense INT8, weights in archived flash
(constants fitted on E006 rung 1 only; E004 is the only other check so far, 7.3 % error).

Held-out networks: all 256-input, 10-output MLPs with hidden widths NOT used by the MNIST model (64, 64).
They are compiled by compiler/eclipse_compile.py, built as calc/eclipse_compiled_dense_int8 (COMPMLP), and run
in CEmu on the same 1000 MNIST test images (golden logits from the host integer reference). The program now
times one inference with the shared benchmark protocol (31 repetitions, median).

Predicted cycles per inference (model output, before any measurement):

| network | MACs | predicted cycles |
| --- | --- | --- |
| h1 256-16-10 | 4256 | 2,733,226 |
| h2 256-32-10 | 8512 | 5,436,033 |
| h3 256-40-40-10 | 12240 | 7,906,910 |
| h4 256-48-24-10 | 13680 | 8,780,590 |
| h5 256-64-32-10 | 18752 | 12,016,608 |

Prediction 1: mean absolute percentage error over h1 to h5 is at most 15 %. (G4 threshold.)
Prediction 2: no single network is off by more than 25 %.
Prediction 3: the error is larger for the smallest networks (h1), where the constant cost of the requantization
and the last layer's no-requantization kernel (kernel 2, which the model treats as requantized) is a bigger share.
Falsified if prediction 1 or 2 fails. Prediction 3 is checked by the pattern in the results.

Falsifying numbers: MAPE above 15 %, or any single network error above 25 %.
Every network must reproduce the golden logits bit-exactly (mismatch count 0) before its timing counts.
Timing protection: the largest network is about 12 M cycles, below the 16.7 M range of the 24-bit CPU timer
(the timer wraps). Label of results: CEmu-standin-rom.

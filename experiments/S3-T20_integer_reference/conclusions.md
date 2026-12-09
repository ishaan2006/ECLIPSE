# Conclusions

[host-int] T17 loss 1.6005824859 versus [host] QAT 1.5920306472 (+0.537%); T19b loss 3.7681541481 versus QAT 3.7819709061 (-0.365%). Both pass the 5% conversion threshold.

The bugs were saturation of residual activations to int8, selecting top-32 neurons after clipping, and clipping absolute attention scores before subtracting their maximum. The corrected contract also converts GRU state /127 to Q7 /128 and uses sufficient precision plus float32 epsilon in integer RMSNorm. Frozen lookup tables now travel in IR metadata.

The golden replies are readable text, but semantic quality is weak: T17 recalls Maya correctly but answers 6*7 as 47; T19b emits 66*777 for that question, and emits arithmetic for the name question. Exact evaluator injection computes the emitted expression correctly; it cannot repair the model's expression. These are observed limitations, not successful answer-accuracy results. A 32-token cap does not imply 32 model steps when <end> occurs early; T23 still requires its own 32-step performance/parity runs.

Uncompressed weights are 4,408,345 bytes and exceed the 42-sector archive budget. T21 must resolve storage and repeat quality/goldens if it changes effective weights.

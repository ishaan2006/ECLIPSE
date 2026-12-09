# E028 hypothesis

Question: which measured operation consumes the largest share of one S2MIX token on [CEmu-standin-rom]?

Prediction: INT8 requantization consumes at least 50% of measured per-token runtime across the 31 repeated one-token profiles. This is falsified if the median requantization share is below 50%, or if any other instrumented operation has a larger median share.

Protocol: instrument embedding, RMSNorm, requantization, attention, MLP matmuls, and output head using `timer_GetSafe(2, TIMER_UP)`. Use one token per profile and 31 timed repetitions after one warm-up. The 32 kHz safe timer is selected because a full token exceeds the 24-bit CPU timer's interval.

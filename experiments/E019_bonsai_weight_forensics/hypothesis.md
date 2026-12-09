# Hypothesis for E019 (written BEFORE the download or the run)

Question: how do PrismML's released Bonsai 8B weights (unpacked export) differ from the Qwen3-8B base weights, per
projection category, compared with naive "sign + mean-abs scale" rounding of the base weights?
Script: tools/bonsai_forensics.py (self-test passes: naive sign agreement 1.000, rotation case flagged).

Predictions (falsification number in brackets):
1. Overall sign agreement between Bonsai codes and the base weights' signs lies between 0.70 and 0.76 (the range the
   project quoted for E019 in ECLIPSE_AGENT.md section 9, P4-T06) [falsified if the all-category value is outside it].
2. Bonsai is further from the base weights than naive rounding in relative weight error [falsified if it is closer].
   Reason: the bonsai_forensics docstring says that if this holds, the weights were optimised for function, not for
   matching the base weights.
3. Flips concentrate on small-magnitude weights (flip rate in the lowest magnitude bin > 2 x the highest bin)
   [falsified if not]. Reason: this is the signature of error-compensating rounding (GPTQ/OBS-like).

Measured quantities are reported as they are. Model files are deleted after the run (manual P3-T06 acceptance).

# E039 conclusions

The E038 counterfactual loop direction was measurable, but projecting it out did not change expression-answer correctness on the 133-row selection split. All eight clamp-free configurations had paired `b-c=0` and `p=1.0`. The four width-32 variants each clamped one or more codes and were rejected. The direction edit is rejected; no candidate qualified for the one-time 150-row arithmetic and old-eval checks.

The independent 20-prompt fixture confirms `[host-int]` equality between `reference.stage3_integer_ops.relu_squared_expert` and the QAT expert computation with an edited INT8 code, at its explicitly scaled integer output. The experiment does not establish device behavior.

# S3-T15 integer operations hypothesis

[host] Hypothesis: hand-computed signed integer cases for minGRU mixing, attention weights, router tie-breaking, top-32 selection, factorized head, sampling and copy selection will match the implementation exactly. The float modules, when given the same already-quantized inputs/weights, will differ from integer outputs by at most one output quantization step after dequantization. Falsifier: any hand case mismatch, wrong tie winner, or absolute quantization error above one step.

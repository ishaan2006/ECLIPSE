# S3-T21 storage feasibility (preregistered)

The measured INT8 blob is 4,408,345 bytes; 42 payload sectors allow at most 2,751,504 bytes before runtime/tokenizer overhead. Lossless generic compression was insufficient in an exploratory size check.

Prediction: grouped symmetric INT4 storage for linear weights, preserving INT8 embeddings and Q12 norms, fits at most 40 sectors and increases integer held-out loss by at most 5% against the same checkpoint's QAT loss. Begin with group size 32, then group size 16 if quality fails. Each group's integer step is ceil(max(abs(weight_code))/7), minimum 1. Codes round nearest, ties away from zero, clamp [-7,7]; reconstructed codes are clipped to [-127,127]. Effective integer weights change, so all deployment goldens must be regenerated from reconstructed weights. No original checkpoint or evaluation data is modified.

Falsification: payload exceeds 40 sectors, or bot-token loss on the existing 45-conversation evaluation exceeds 1.05 times QAT. Run the pipeline-first T17 and final T19b models. If both grouped variants fail, consider a documented smaller-model or mixed-precision route; never label a lossy roundtrip as bit-exact against original weights.

The original runbook suggested ternary/2bit storage before its INT8 kernel fallback was selected. INT4 is a reversible packing experiment, not an assumed acceptable deployment result.

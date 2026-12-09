# F96 hypothesis

Labels: `[v2]` runtime injection follows the R1 rule: remove token ID 929 only when it is the first token of an encoded calculator result; `[mine]` training deliberately encodes the result in its surrounding reply context, so its sequence can differ from standalone runtime encoding.

Prediction: on the 2,657 training rows, rows containing a `<calc>` result will expose at least one standalone-result token difference under runtime injection, while rows without `<calc>` will match exactly. The falsifying count is **0 differing rows among calc rows**. This is a diagnostic parity comparison, not a model-selection result.

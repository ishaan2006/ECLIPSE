# S3-T11 C evaluator hypothesis

[host] Hypothesis: a recursive-descent C evaluator using only checked 32-bit intermediates for signed-24-bit add/subtract/multiply/divide will match every one of the 311 committed Python golden vectors in CEmu, including overflow and division by zero. Falsifier: any nonzero mismatch count, parser crash, or hot-path `long long` arithmetic.

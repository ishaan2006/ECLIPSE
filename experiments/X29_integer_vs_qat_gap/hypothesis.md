# X29: integer reference vs QAT forward on the 133 selection rows

Written before running. Disclosure: I had already read that the committed E048 integer run (int8, numbers, whole, keep929) reports 107/133 correct; I had not read the QAT counterpart.

Gate quoted from the repo (experiments/E044_dust_polish/hypothesis.md and docs/ffn_observatory/specs/R41_integer_parity.md): "Skip E044 if the gap is less than 3 rows"; the signed gap is `qat_correct - integer_correct` and E044 runs when it is >= 3 (`E044_MIN_GAP_ROWS`).

Setup: shipped checkpoint, 133 selection rows, shipped decode mode (numbers constraint, whole prompt, keep929), QAT backend [host] vs int8 integer backend [host-int], scored by the same evaluator, paired through `integer_parity_cli gap`.

Predictions:
1. Signed gap (qat_correct - integer_correct) is below 3, so E044 is skipped. Falsified if signed gap >= 3.
2. The two backends are not bit-identical: at least 1 row has differing generated tokens, and at most 20 of 133 rows differ. Falsified if 0 rows differ or more than 20 differ.
3. Paired counts: discordant rows (qat_only + integer_only) are at most 8. Falsified if more than 8.

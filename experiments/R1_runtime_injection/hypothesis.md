# R1 runtime injection hypothesis [host]

The runtime currently adds the standalone tokenizer's leading `▁` token (ID 929) before a calculated result, although training places result digits directly after `</calc>`. Removing only that leading token will make injected result `162` encode as `[985, 992, 983]` and align runtime tokenization with the training sequence.

The hypothesis is falsified if the unit test for `162` does not produce exactly `[985, 992, 983]`. After the change, run and report a separate injected-mode loop census on the same 133-row selection split. Do not change or rewrite any E038–E041 measurement.

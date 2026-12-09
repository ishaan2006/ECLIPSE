# R1 runtime injection results

The frozen tokenizer encodes standalone `162` as `[929, 985, 992, 983]` `[host-int]`. The runtime helper drops only the leading token 929, and the unit test verifies the injected token sequence `[985, 992, 983]` `[host-int]`.

The only post-change model measurement was an injected-mode loop census on the 133-row selection split: 7/133 repeated `</calc>` replies, or 5.26% `[host]`. This is reported separately; the committed E038 and E039 measurements were not changed. No other model evaluation, training, or weight edit was run for R1.

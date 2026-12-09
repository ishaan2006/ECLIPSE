# O32 loss-mask visualizer

**Spec:** [`FFN_OBSERVATORY.md`, R32](../architecture/FFN_OBSERVATORY.md#r32--loss-mask-visualizer)  
**Implementation:** `tools/ffn_observatory/research/loss_mask_view.py`  
**Acceptance:** `tests/test_s3_o32_loss_mask_visualizer.py`

Displays each supplied token's trainable, injected-result, padding, or context role and reports loss on padding or injected results. It also flags leading token 929 at the start of an injected result, the known insertion risk. It accepts caller-supplied encoded arrays; it does not open a dataset or checkpoint. `[host]`

Acceptance uses hand-built fixtures only. It confirms zero loss for injected-result tokens and padding and catches a synthetic repeated-929 case. It does not assert that any training run is free of the issue.

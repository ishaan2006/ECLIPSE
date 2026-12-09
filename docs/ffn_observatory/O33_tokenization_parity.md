# O33 train/runtime tokenization parity

**Spec:** [`FFN_OBSERVATORY.md`, R33](../architecture/FFN_OBSERVATORY.md#r33--trainruntime-tokenization-parity)  
**Implementation:** `tools/ffn_observatory/research/tokenization_parity.py`  
**Acceptance:** `tests/test_s3_o33_tokenization_parity.py`

Encodes a supplied conversation with the training encoder and a runtime-style encoder, then aligns token differences so an insertion does not shift later comparisons. Runtime calc-result encoding uses the same injected-result helper as the runtime path, which strips a leading 929. `[host]`

Acceptance uses synthetic tokenizer fixtures, including one that deliberately emits 929 for a standalone result. It does not score model outputs or read evaluation/probe rows.

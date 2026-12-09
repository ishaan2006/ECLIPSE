# R32 loss-mask visualizer and R33 train/runtime tokenization parity [host]

Modules: `tools/ffn_observatory/research/loss_mask_view.py` (R32), `tools/ffn_observatory/research/tokenization_parity.py` (R33).
Tests: `tests/test_ffn_research_lossmask_tokparity.py` (new), `tests/test_s3_observatory_training_diagnostics.py` (existing, fake processor now has `serialized_model_proto`).

## R32: what it checks
- `check_loss_mask`: every token id 929 inside ANY injected `<calc>` span is a violation (`leading_space_token_in_injected_result`), at any position in the span, whatever its weight. Injected spans with weight > 0 and padding with weight > 0 are also violations.
- `build_training_view_rows(token_ids, loss_mask, spans, seq_len=...)`: one row per input position, mirroring `train/stage3_dataset.py:sample_chat_batch` (input t, target t+1, weight of the target). Positions past the sequence are `ignored` (not zero-weight labels). In-sequence targets with weight 0 are `zero_weight_label`. `target_is_end_token` marks `<end>` (id 5).
- `reconstruct_weighted_loss(nll, weights)` = `sum(nll*w) / max(sum(w), 1)`, the trainer's normalisation. All-zero weights give 0.0.
- Loss weights must be numeric. `None` is refused (missing is not zero).
- Packing: the training path has none. One example per row, padded with token 2 and weight 0.

## R33: what it checks
- `compare_conversation_encodings(conversation, processor, runtime_processor=None, expected_tokenizer_sha256=None)` returns `parity_rule_version` (`o33-parity-v1`), the tokenizer fingerprint (SHA-256 of `serialized_model_proto()`), both streams, the training loss mask, and classified differences.
- Intentional difference (named, versioned): a training-only 929 inserted before an injected result digit run. The runtime strips it (`encode_calc_result_tokens`).
- Flagged: any other 929 difference (`unexpected_929`), and any other difference (`unexplained_difference`). Both counts appear in the report.
- Tokenizer mismatch (two processors with different fingerprints, or a pin that differs) raises `TokenizerMismatchError` before any comparison.

## Usage
```python
import sentencepiece as spm
from tools.ffn_observatory.research import tokenization_parity as parity
processor = spm.SentencePieceProcessor(model_file="datasets/stage3_tok_v1/tok_v1.model")
report = parity.compare_conversation_encodings(conversation, processor)
assert report["unexpected_929_count"] == 0
```

# O35 per-token learning curves

**Spec:** [`FFN_OBSERVATORY.md`, R35](../architecture/FFN_OBSERVATORY.md#r35-per-token-learning-curves)  
**Implementation:** `tools/ffn_observatory/research/token_curves.py`  
**Acceptance:** `tests/test_s3_o35_token_learning_curves.py`

Tracks correctness for each immutable development-probe row at declared checkpoint steps, with missing checkpoints and unscored rows represented as gaps. Stable row IDs make output independent of batching order. `[host]`

Acceptance uses synthetic monitor rows. The probe is monitor-only; this diagnostic's results are not selection inputs. No probe split data is loaded.

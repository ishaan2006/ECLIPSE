# stories260K memory budget (P3-T05.3, draft from host measurements)

| item | bytes | where | note |
| --- | --- | --- | --- |
| int8 weights + Q16 row scales + Q12 norm weights | 274,784 | archive (flash) AppVars, read in place | measured from compiler/convert_llama2c_checkpoint_to_eclipse_ir.py output; one AppVar holds at most about 65.5 KB, so split into at least 5 AppVars |
| tokenizer strings | 2,639 | archive | length-prefixed |
| KV cache, int16 Q8, 128 positions | 81,920 | RAM | 5 layers * 128 * 32 * 2 (k,v) * 2 bytes |
| activations (x, q, k, v, hidden 172 * 2, logits 512 * 4) | about 6,000 | RAM | to be measured on the calculator build |
| tables (exp 1024, sigmoid 1024 as int32, rope 128 * 4 * 2) | about 9,000 | RAM or archive | exp/sigmoid could be uint16 |
| Total RAM estimate | about 97,000 | | limit about 154,000; fail fast below 140 KB free |

Open issue: the integer reference uses int64 accumulators in a few places (matmul scaling, softmax). On the eZ80
int64 is software emulated. The first calculator port keeps int64 for bit-exactness; narrower arithmetic is a later
optimization with its own golden-vector check.

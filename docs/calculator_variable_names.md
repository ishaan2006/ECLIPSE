| short name | long meaning |
| --- | --- |
| ECLRES | AppVar holding the saved eclipse_result_block_t (1326 bytes, verified by _Static_assert); written only when ECLIPSE_SAVE_RESULT_APPVAR is defined (needs LibLoad) |
| ERSTEST | P1-T01/T02 self-test program (test_value=12345); RAM only in emulator tests |
| MLPW | P2-T04 INT8 MLP weight blob (21120 bytes): layer 1, 2, 3 int8 weights (IR blob, archived AppVar) |
| MLPI1 .. MLPI4 | P2-T04 test images 0..999, 250 per AppVar, 256 uint8 pixels each (64000 bytes, archived) |
| MLPLBL | P2-T04 labels of the 1000 test images (1000 bytes, archived) |
| MLPGOU | P2-T04 expected int32 logits for the 1000 images from the host reference (40000 bytes, archived) |
| MLPINF | P2-T04 program name (INT8 MLP inference on the calculator) |

Note on archived AppVar pointers (measured on the stand-in ROM, CEmu, OS 5.3): `os_ChkFindSym`'s data pointer
sits 12 + strlen(name) bytes before the payload. Program MLPINF adds that offset and checks the first four weight
bytes at start-up (fatal error on mismatch). Re-check this on the physical calculator (H008).
| LLOPW | P3-T05.4.1 stories260K layer-0 weights for the op test (magic LLOP, Q12 norm, int8 Wq and W1, row scales) |
| LLOPIN | P3-T05.4.1 four op-test input vectors, int32 Q16 [64] |
| LLOPGO | P3-T05.4.1 expected int32 outputs for rmsnorm, Wq and W1 per input |
| LLW00 .. LLW04 | P3-T05.4.3 stories260K weight chunks (5 archived AppVars, each at most 65512 bytes, magic "LLW<n>" first; tensor locations in calc/infer_llama_stories260k/src/llama_weight_layout.h) |
| LLTOK | P3-T05.4.3 stories260K tokenizer blob (2639 bytes; tokens are length-prefixed) |
| LLTAB | P3-T05.4.4 stories260K tables: magic "LLTB", exp int32 [1024], sigmoid int32 [1024], rope cos and sin int32 [64 x 4] (64 positions) |
| LLFIN | P3-T05.4.4 teacher-forced input token IDs (8 int32: BOS then the first 7 golden tokens) |
| LLFGO | P3-T05.4.4 expected int32 Q16 logits per position (8 x 512) from the 64-position host reference |
| LLAMAI | P3-T05.4 program name (stories260K forward pass on the calculator) |
| LTOPIN | P5-T01.3.2 S2LUTOP input: 256 int32 Q16 values (normed embedding of BOS, layer 0 FFN norm), 1024 bytes, archived |
| LTOPW | P5-T01.3.2 S2LUTOP weights: layer0.w1 packed ternary, 2-bit slots low first, 640 x 64 bytes = 40960 bytes, archived |
| LTOPS | P5-T01.3.2 S2LUTOP group scales: layer0.w1 uint16 Q8.8, 640 x 2 = 2560 bytes, archived |
| LTOPGO | P5-T01.3.2 S2LUTOP expected int32 Q16 outputs (640), 2560 bytes, archived |
| S2LUTOP | P5-T01.3.2 program name (Stage 2 ternary LUT dense layer on the calculator) |
| ECSW00 .. ECSW41 | P5-T01.4.1 Stage 2 ternary matrices, index 7 x layer + slot (wq, wk, wv, wo, w1, w2, w3): magic "S2MT", 2-bit packed weights, then uint16 Q8.8 group scales at the per-matrix offset in calc/infer_stage2_forward/src/stage2_weight_layout.h |
| ECSE0 .. ECSE7 | P5-T01.4.1 Stage 2 tied embedding, 128 rows per AppVar: magic "S2EM", int8 codes (32768 bytes), int32 Q16 row scales (512 bytes) |
| ECSN | P5-T01.4.1 Stage 2 RMSNorm weights, int16 Q12, 13 vectors (attention and FFN per layer, then final): magic "S2NO" |
| ECSR | P5-T01.4.1 Stage 2 RoPE cos and sin rows, int32 Q16, 128 positions x 16 pairs: magic "S2RO" |
| ECST | P5-T01.4.1 Stage 2 exp table (1024) and sigmoid table (1024), int32 Q16: magic "S2TB" |
| ECTKN | P5-T02 Stage 2 tokenizer piece table, 1024 records of 27 bytes after a 4-byte header (uint8 length, 24 piece bytes, int16 score); archived (27,652 bytes). Built by compiler/export_stage2_tokenizer_for_calculator.py |
| ECTKG | P5-T02 20 golden prompts (ASCII text, SentencePiece token IDs), 194-byte records after a 4-byte header; archived (3,884 bytes) |
| ZPX | P6-T02.1 same-layer activations for the INT8 zero-point kernel: uint8 (code + 128), 256 bytes (not a magic-tagged file) |
| ZPW00 .. ZPW03 | P6-T02.1 same-layer zero-point weights, uint8 (ternary code + 128), 160 rows x 256 per AppVar (40,960 bytes each) |
| ZPGO | P6-T02.1 expected INT8 accumulators, 640 little-endian int32 values (2,560 bytes) |

## Stage 2 mixed program (P4-T11.4.2)

- `ECI<mm><c>`: INT8 row-scale chunk c of matrix index mm = 7 * layer + slot (magic `S2I8`, codes uint8 with +128, row scales uint32 Q24, row code sums int32). Written by compiler/pack_stage2_mixed_into_appvars.py.

## Stage 3 (S3)

- `S3TKN`: S3-T07 Stage 3 `tok_v1` piece table (1,024 records of 27 bytes after a 4-byte header; IDs 3..9 are `<user>`, `<bot>`, `<end>`, `<calc>`, `</calc>`, `<ste>`, `<normal>`). Built by `compiler/export_stage3_tokenizer_for_calculator.py`.
- `S3TKG`: S3-T07 20 Stage 3 golden prompts and expected token IDs (194-byte records after a 4-byte header).
- `S3TOK`: S3-T07 calculator tokenizer verification program (`calc/infer_stage3_tokenizer`).
- `S3ACO`: S3-T13 Stage 3 dictionary autocomplete and next-word table (2,500 lowercased ASCII words ranked by frequency plus 5 next-word indices per word; 65,008 payload bytes, magic `S3AC`). Built by `compiler/build_stage3_autocomplete.py`.
- `S3ACG`: S3-T13 100 Stage 3 autocomplete golden prefix / next-word queries and expected 5 suggestion indices (4,204 payload bytes).
- `S3AUTO`: S3-T13 calculator autocomplete verification program (`calc/stage3_autocomplete`).
- `ECLCAS0`, `ECLCAS1`, `ECLCAS2`: Stage 3 computed-CAS overlay image, parts 0-2 (65,000 bytes each except the last), copied into VRAM for each math command (`tools/build_stage3_cas_overlay.py`).

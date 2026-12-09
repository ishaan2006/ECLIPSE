# E007 format shootout on MNIST (status: low-bit rows host done (P3-T04); calculator rows for INT4/binary not built; LGN and INT8 rows done)

Question (manual section 10.4): accuracy, cycles, weight bytes and peak RAM for INT8, INT4, ternary, binary,
LUT kernels and the logic gate network on the same MNIST task.

Only the logic gate network (LGN) row exists so far. No calculator cycle or accuracy-on-device numbers exist here.

## Logic gate network artifacts (P2-T05), host only

Produced by `.venv/bin/python train/train_mnist_logic_gate_network.py` (seed 0, 10 relaxed epochs, tau 10).
Files: `models/mnist_logic_gate_network/` (committed; gate file 160000 bytes).

| Gates per layer (4 layers) | Discretized integer reference test accuracy |
| --- | --- |
| 2000 | 91.55 % |
| 4000 | 94.36 % |
| 8000 | 95.35 % (frozen artifact) |

The manual's target is 97 %. Each doubling of gates added about one point at four times the training cost,
so growth stopped at 8000 (see DECISIONS.md). The 2000 and 4000 runs are not frozen.

Calculator implication: 32000 gates x 5 bytes = 160000 bytes, so the gate table needs at least three AppVars
(each at most about 65,512 bytes). P2-T06 must split it.

## Logic gate network on the calculator (P2-T06), CEmu on the stand-in ROM [CEmu-standin-rom]

Status: byte variant and bit-sliced variant are both bit-exact on the 100 golden images (L2) and timed (L3).
The device run is part of H008's program family; a device run of LGNINF/LGNBIT is not yet queued (see P2-T07).

| Variant | Program | Bit mismatches (100 golden images) | Median cycles per run | Cycles per image |
| --- | --- | --- | --- | --- |
| byte (one image per pass) | LGNINF | 0 | 55614589 (one image) | 55614589 |
| bit-sliced (8 images per pass) | LGNBIT | 0 | 54725440 (8 images) | 6840680 |

Shared facts: gate table 160000 bytes in four archived AppVars (LGNG01..LGNG04, 40000 bytes each); signal array
32768 bytes in RAM (768 input bytes plus 32000 gate outputs); golden inputs LGNGIN (25600 bytes), expected
counts LGNGOU (2000 bytes). FNV-1a 32 of all counts is 3421767940 on both host and calculator. Golden accuracy on
the 100 images is 98 of 100 (host reference). Host accuracy on all 10000 test images is 95.35 % (P2-T05).
Rows are in `results.csv`.

Build: `make -C calc/infer_logic_gate_network` (LGNINF) and `make -C calc/infer_logic_gate_network LGN_VARIANT=bitsliced`
(LGNBIT, separate obj_bitsliced folder). AppVars: `calc/infer_logic_gate_network/make_lgn_appvars.py`. Test:
`tests/test_lgn_inference_in_cemu.py` (marker emulator).

## Low-bit rows (P3-T04), host only

Hypothesis (committed before the run): `hypothesis_low_bit_rows.md`. Script: `train/train_mnist_low_bit_formats.py`
(same float pretraining as the INT8 script, same QAT budget; the INT8 control reproduces 98.01 %).
Summary: `summary_low_bit_rows.md`. Raw: `raw/low_bit_rows.json`. Rows: `results.csv` (variant names `low_bit_*`).

| format | weight bytes | host test accuracy (%) |
| --- | --- | --- |
| INT8 per layer (control) | 21120 | 98.01 |
| INT4 per layer | 10560 | 96.49 |
| ternary, group 128 | 5280 | 95.82 |
| binary, per row | 2640 | 92.34 |
| ternary LUT (group 4) | 5280 | 0 mismatching images vs direct dot product (layer 1, all 10000 test images) |

Accuracy is a host fake-quant forward, not an integer reference. No calculator cycles exist for these rows.

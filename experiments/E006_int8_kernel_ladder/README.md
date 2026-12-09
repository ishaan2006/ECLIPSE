# E006 INT8 kernel ladder (status: rungs 1 to 3 measured in CEmu; rung 4 (evolved kernels, P4) not started)

Question (manual section 10.4): how fast is each rung of the INT8 dense-kernel ladder on the calculator?

Rungs 1 to 3 are measured in CEmu (sections below). Rung 4 (evolved variants, P4-T03) is not started.

## Frozen model (P2-T02): `mnist_int8_mlp`, 256 -> 64 -> 64 -> 10, no biases

Produced by: `.venv/bin/python train/train_mnist_int8_mlp_qat.py` (seed 0, 30 float epochs, 10 QAT epochs).
Source files: `models/mnist_int8_mlp/` (committed). Checkpoint `build/mnist_int8_mlp_qat.pt` is gitignored.

Measured on the host (not on a calculator, not in CEmu):

| Quantity | Value |
| --- | --- |
| Float test accuracy, no quantization (10000 MNIST 16x16 test images) | 97.48 % |
| Fake-quantized test accuracy after QAT | 98.01 % |
| Integer reference test accuracy (frozen IR) | 97.96 % |
| Integer minus float (before QAT) | +0.48 points |

The manual's float target (>= 98 %) was not met. A 30-epoch probe (scratch, not committed) gave
97.48 % without biases and 97.61 % with biases. The manual adds biases only below 97 %, so the
no-bias model stays. The integer model is within 0.5 points of the float model, and gate G2 needs 97 %.

## SHA-256 of frozen artifacts

```text
ac872d97880624476c98c697b61f1cfdfd4e3ab685462a28339045ca12f2feef  models/mnist_int8_mlp/mnist_int8_mlp.eclipse.json
4de7c93f7d9f7f6a8f2235fc6018f2f85b168b1f822e224446b501f81d7e9a30  models/mnist_int8_mlp/mnist_int8_mlp.eclipse.bin
d817bc684b8db343763a1a6417767710dbcaec67d26f8eb55d984e1e2ec2e6a0  models/mnist_int8_mlp/training_summary.json
9237e08d604da2f63de3f7c1458c8736b57d6d0180cb2068d6a23af1222bb075  models/mnist_int8_mlp/golden/hidden_1_uint8_100x64.bin
a6590e9d73d6b41bdf89d7755523cfc10e2042d070c00d42dffd16786ebc9526  models/mnist_int8_mlp/golden/hidden_2_uint8_100x64.bin
c7abf3b2e6ae5dc182bdc7e033365b125aedab1c0c6a2dde23b9de606a924fff  models/mnist_int8_mlp/golden/inputs_uint8_100x256.bin
3e5b93a9eda9ed0b0cd01693c08df28281cdf2fa68f0a3c45d076cd9ad4083d0  models/mnist_int8_mlp/golden/logits_int32_100x10.bin
bb54a3bbcb1cbbfb25f0eab433279f9dc1697605c1252392d1cffe2df5c4afc0  models/mnist_int8_mlp/golden/manifest.json
```

## Design notes that differ from the manual text

- Weight scale is one symmetric scale per layer, not per output row. The integer reference takes one
  requantization multiplier per layer, so per-row scales would need a per-row multiplier table.
- Golden vectors are stored as four concatenated binaries (inputs, hidden 1, hidden 2, int32 logits),
  not one file per case. The calculator loads whole AppVars, so this is simpler.
- Requantization multipliers: layer 1 = 210 >> 17, layer 2 = 161 >> 15 (see `training_summary.json`).

## Calculator MLP program MLPINF (P2-T04), CEmu on the stand-in ROM

Status: L2 bit-exact and L3 cycles measured in CEmu [CEmu-standin-rom]. Device run is H008 (P2-T07).

| Check | Result |
| --- | --- |
| Golden 100 cases, logit mismatches | 0 |
| All 1000 test images, logit mismatches | 0 |
| Correct classifications of 1000 test images | 977 (97.7 %), equal to the host reference |
| FNV-1a 32 of all logits | 1676068399 on both host and calculator |
| Median cycles per inference (31 runs, one image) | 14157630 (min = max, deterministic) |

Rung: plain C (rung 1 of the ladder). Measured with the shared protocol in `calc/eclipse_common/eclipse_benchmark_protocol.h`.
Run command: `make -C calc/infer_mnist_int8_mlp` then `tools/run_calculator_program_in_cemu` with the 7 AppVars
from `build/P2-T04` (`make_mlp_appvars.py` builds them). Test: `tests/test_mlp_inference_in_cemu.py` (marker emulator).
Results are in `results.csv`; that file's git_commit column records the base commit f48a32e. The MLPINF
change itself is committed in the P2-T04 commit.

Bugs found and fixed while bringing it up (all are measured facts, not guesses):
1. os_ChkFindSym's data pointer is 12 + strlen(name) bytes before the AppVar payload on the stand-in ROM. Fixed in
   the program; checked at start-up (fatal error on mismatch).
2. A stale requantization constant (from a 10-epoch training run) broke every logit. The constants now come from
   the frozen IR, and `tests/test_mlp_program_constants_match_ir.py` checks them.

## Rungs 1 and 2 (P3-T03.1), [CEmu-standin-rom]

- Rung 1: plain C, program MLPINF (`MLP_VARIANT=plain`). Rung 2: zero point, program MLPZINF
  (`make -C calc/infer_mnist_int8_mlp MLP_VARIANT=zero_point`), weights in AppVar MLPZ (uint8 = int8 + 128).
- Hypothesis (committed before the build): `hypothesis.md`.
- Run: 3 CEmu runs per rung, 31 timed inferences each (median), all 1000 images checked, logit FNV-1a 32 compared with
  the host. Raw runs: `raw/rung1_plain_run1..3.json`, `raw/rung2_zero_point_run1..3.json`. Table: `summary_rungs.md`.
- Result: rung 1 median 13485088 cycles per inference; rung 2 median 13158190 (saving 2.42 %). Both bit-exact: 0 mismatches
  on the 100 golden and 1000 images, 977 correct, hash equal to the host.
- Rung 1 is 4.8 % faster than the 14157630 measured for the original P2-T04 binary. The arithmetic is identical; the
  change is the code shape after moving the dot product into a helper (P3-T03.1 refactor). Both rungs were measured
  from the same source, so the comparison above stands.
- Reproduce: see `analysis_rungs.py` docstring; the runs use the same runner command as tests/test_mlp_inference_in_cemu.py
  with --send-archive for every build/P2-T04/*.8xv and --send for the program under test.

## Rung 3 (P3-T03.2): MLT assembly inner loop, [CEmu-standin-rom]

- Program MLPMINF (`make -C calc/infer_mnist_int8_mlp MLP_VARIANT=mlt`): zero-point weights (AppVar MLPZ) and the dot
  product in `calc/infer_mnist_int8_mlp/asm/dot_row_mlt.s` (MLT, no reliance on the upper byte of MLT's 24-bit result).
- Hypothesis and design (committed before the assembly ran): `hypothesis.md`.
- Result: median 2961364 cycles per inference over 3 runs (identical), bit-exact on 1000 images (0 mismatches, 977
  correct, hash equal to the host). Speed-up over rung 2: 4.44 x (predicted band 4 x to 10 x: holds).
- Manual rule 4.3 ("too good" above 3x): treated as a bug until proven. Evidence: the bit-exact checks pass on 1000
  images and the negative control below fails as it should; the arithmetic removes the 8-bit multiply library call
  (E002: about 416 cycles per operation). Per weight the cost is about 140 cycles (rung 2: about 620).
- Negative control: layer 1 of MLPZ XOR 0x20 in every byte after the four guard bytes (whole tensor). Result: 10000
  logit mismatches and 358 correct images. The check detects a changed tensor. (A first control that also changed the
  four guard bytes stopped with the start-up fatal error, which is also a valid detection.)
- Not resolved: whether MLT leaves bits 16..23 of a 24-bit register defined on device. The design avoids depending
  on it; the question stays open in FACTS.md.

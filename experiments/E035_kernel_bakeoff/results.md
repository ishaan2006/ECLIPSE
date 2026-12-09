# E035 256x256 ternary kernel bake-off

- Result label: `[CEmu-standin-rom]` (OS 5.3 stand-in ROM; no physical-device result).
- Fixture: `golden/stage3_kernel/e035_matrix.json`; 256 signed-int8 inputs; 32 active trits per row; host int32 outputs; fixture SHA-256 in TASKS.json.
- CEdev 19.1.0 program: `calc/stage3_kernel_bakeoff/bin/S3KERN.8xp`. Four lookup representations ran from the same archived matrix and were compared against all 256 host outputs. Existing `dot_row_mlt.s` is the MLT INT8 baseline. Every arm reported zero mismatches.
- Timing used Timer 2 at 32,768 Hz to avoid the 24-bit CPU timer wrap. Each kernel has 31 CEmu samples; result block medians/min/max and mismatch counts appear in `build/cemu_runs/S3-T10.2-measured` (ignored). `results.csv` records the retained summary.
- Median ticks: bit-plane 29,261; 5-trit 183,738; 4-trit 101,747; column-major active-skip 15,809; MLT INT8 5,816. Ratios to MLT: 5.03x, 31.59x, 17.49x, and 2.72x respectively. No lookup arm meets the 3x speedup kill criterion; choose MLT INT8 with the smaller fallback model.
- Archived weight bytes per full layer are 65,536 for bit-plane, 5-trit, 4-trit and MLT (counted from the complete row/group loops); active-skip reads 65,536 bytes once to build its column lists, then reads those lists from RAM during inference. These are source-derived read counts, not a hardware flash-bus trace.
- Tables hold signed 16-bit subset sums; the reused subset table is 256-byte aligned. The C source builds a group table per input and then processes all output rows. The active-skip path uses a dense `switch` dispatch. The baseline invokes the existing MLT assembly kernel; lookup arms are C implementations compiled to eZ80 code rather than hand-written assembly. Therefore this bake-off measures these executable C prototypes and establishes no claim about a separately hand-tuned assembly port.
- Timer intervals are measured 32 kHz ticks; they are not CPU cycles. CEmu timing is relative evidence only.

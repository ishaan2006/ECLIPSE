# Clean-clone reproduction (P6-T04)

Date: 2026-11-10 (pass 18). Method: `git clone ~/TIG1 <new empty temp dir>` from main at 63012d4, then the README
steps only. Labels: [CEmu-standin-rom] for every number. Compared with the committed experiment `results.csv` files.

## Deviations from a strict README build (all outside git, all recorded here)

1. CE toolchain v15.0 was not reinstalled; the clone's `CEdev` is a symlink to the installed toolchain of this Mac.
2. The stand-in ROM was not copied; the clone's `eclipse_private/calculator.rom` is a symlink to the private copy.
3. `datasets/` (MNIST and TinyStories, downloaded earlier) and `third_party/tinyllamas/` (downloaded earlier from
   Hugging Face) are symlinks to the local copies. They are needed only for the MLP and LLAMAI AppVars.
4. `third_party/CEmu` was built with `tools/eclipse_cemu_runner/build_cemu_headless.sh` exactly as written (pinned
   commit 430510c, dump-ram patch). This step was not shortcut.
5. The venv was made with `python3 -m venv .venv` and `pip install -r requirements.txt` exactly as written.

## Defect found by the clean clone (fixed)

The README omitted `PYTHONPATH=$PWD` for the host scripts. The generator `make_stage2_ternary_ops_appvars.py` failed
with `ModuleNotFoundError: No module named 'reference'`. Fixed in README.md (commit on main after 81ab040).

## Results

| Headline number | Committed value (experiment) | Clean clone | Status |
| --- | --- | --- | --- |
| MLP rung 3, MLT assembly, median cycles per inference (E006) | 2,961,364 cycles | 2,961,364 cycles, 0 logit mismatches on 1000 images, 977 correct, logits FNV-1a 32 = 1676068399 (equal to host) | Reproduced |
| Ternary LUT layer, median ticks 32 kHz (E023 S2LUTOP) | 74,275 ticks | 74,275 ticks, 0 mismatches | Reproduced |
| INT8 zero-point MLT layer, median ticks 32 kHz (E023 ZPMLT) | 14,472 ticks | 14,472 ticks, 0 mismatches | Reproduced |
| Stage 1 LLM forward pass, median ms per token (E020) | 15,718.536 ms (raw ticks 515,065 in all 3 runs) | 515,065 ticks, identical `results.csv` after analysis.py. Greedy check: 32 tokens, 0 token mismatches, 0 logit-hash mismatches | Reproduced |

Other headline numbers are not reproduced in this pass (not attempted, not failed): the MLP rung 1 and rung 2 counts (E006),
the Stage 2 forward pass (E021), and every `[device]` number (H007 to H012, human queue).

Regenerated tracked files: `calc/infer_llama_stories260k/src/llama_weight_layout.h` was rewritten by the packer in the
clean clone and is byte-identical to the tracked file. `build/ir/stories260k.eclipse.{json,bin}` are byte-identical to
the development copy.

Clean-clone copies in `/tmp/eclipse-clean-*` are left in place (outside the repository, not deleted by this pass).

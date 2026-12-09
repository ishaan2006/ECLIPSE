# Device build regression (P1-T05a)

Device builds are made with `make ECLIPSE_DEVICE=1` in any program folder under `calc/`. They define
`ECLIPSE_SAVE_RESULT_APPVAR`, link the LibLoad libraries and write to `bin_device/` and `obj_device/`.
Default builds (`make`) are unchanged: no LibLoad, result block in RAM only.

Checks, all in headless CEmu with the stand-in ROM (`[CEmu-standin-rom]`, not the human's calculator):

1. Device build without LibLoad installed: the screen shows "Need LibLoad" and the run times out.
   This is the expected behaviour and is why LibLoad must be on the calculator.
2. Device build with only `libload.8xv` archived: "ERROR: Library Missing, Library Name: FILEIOC".
   Every LibLoad library the program links must be archived.
3. Device build with all 10 libraries archived from `clibs_separately_in_zip.zip`
   (CE-Programming/libraries release v15.0, downloaded to the gitignored `eclipse_private/`):
   - HWPROF runs to COMPLETE. Free RAM 147563 and free archive 2714378 (emulator build: 150478 and 2751866).
     The difference is the space used by LibLoad and the libraries.
   - BENCHMIC: all 32 kernel medians equal the emulator build (two runs each).
   - BENCHMEM with ECMEM archived: all 32 kernel medians equal `experiments/E003_memory_region_access_cost/results.csv`.

Not checked here: that the `ECLRES` AppVar is actually written. The headless runner reads RAM only. The
save is best-effort in `eclipse_result_block.c`, so the human's `ECLRES` export is the check.

## RAM headroom of ECLCHAT (2026-12-04, `[CEmu-ti84ce-os5.8.2]`)

The OS refuses to start ECLCHAT with `ERROR: MEMORY` when free RAM is too small for the program image
(decompressed image from `0xD1A87F` to the end of `.data`, plus loader overhead).

- Free RAM after sending all 18 AppVars, LibLoad and FileIOC: 152,617 bytes (headless OS 5.8.2 state).
- Before the fix the device image was 150,300 bytes with the hanging-indent layout and the program failed to start; the
  version without it ran with only about 300 bytes to spare (extra RAM variable of 380 bytes: failed).
- Replacing libc `snprintf` with `calc/infer_stage3_chat/src/stage3_mini_printf.c` removed about 5.2 KB. The device image
  is now 145,066 bytes and the program starts with up to 5,000 bytes of other RAM in use (6,000 bytes: fails).
- The makefile renames `snprintf` and `vsnprintf` with `-D` flags. The toolchain links `libnanoprintf.a` with
  `--whole-archive`, so defining the same names collides; renaming leaves libc printf unreferenced and `--gc-sections` drops it.
- `tests/test_stage3_mini_printf.py` compares the mini version with host libc for every format shape in use.
- Probe: send a filler RAM variable made with `convbin -k 8xv` of N bytes before launching and see whether the chat starts.
- 2026-12-04 headroom cut (branch `s3-cas-headroom`, owner decision: make every CAS answer computed). Removed: unit
  conversion, molar mass, triangle solver, prime factorization/phi/modpow/invmod, LU/QR/diagonalize/Gram-Schmidt, the
  help screen, the CHATKEY benchmark hook (and its result-block/FileIOC code), and every lookup table or hard-coded
  answer (24 table integrals, limit table, improper-integral answers, series tables, partial-fraction shapes, STEP hint
  strings). The image went from 144,762 to 116,497 bytes (-28,265). The chat now starts with 34,000 bytes of other RAM
  in use and fails at 36,000. The removed table answers were kept as strict-xfail targets; the computed CAS now
  produces all of them and the tests check them by meaning with SymPy.
- 2026-12-04 computed CAS as a VRAM overlay (same branch). The computed engine (exact canonical expressions,
  factoring, integration strategies with numeric verification, limits, series, solve, ODEs) is 86 KB of eZ80 code,
  so it is not linked into the program. `tools/build_stage3_cas_overlay.py` links it at 0xD40000 (the LCD
  framebuffer) and packs it into archived AppVars ECLCAS0/ECLCAS1 (92,516 image + 12,242 bss bytes, limit
  0xD61280). For each CAS command `src/stage3_cas_overlay.c` points the LCD at a blank 1bpp frame at the end of VRAM,
  copies the image in, runs it on its own 8 KB stack in VRAM, restores 16bpp and redraws the screen. The program
  image went from 116,497 to 83,078 bytes (-33,419) and needs no split parts. The old symbolic code in
  `stage3_calc_eval.c` was deleted; matrix commands keep their own 10 scratch matrices. All 11 emulator cases
  (integrals, solve, diff, ODE, limit, series, factor, matrices) gave correct results `[CEmu-ti84ce-os5.8.2]`;
  the slowest, `integrate sin x/x ,(inf)`, finished 2.9 emulated s after the ENTER key step. Headroom probe (device
  build): the chat starts with 69,000 bytes of other RAM in use and fails at 70,000 `[CEmu-ti84ce-os5.8.2]`, up from
  34,000/36,000. Fillers above 65,512 bytes must be split across AppVars (one AppVar cannot hold more).

## Apparent freeze on the real calculator (2026-12-04)

Symptom: header stuck at `GEN 51/75` (4H mode, STE), the CAS result box already on screen, prompt still in the input
box, keypad dead. Removing the battery was the only recovery (RAM cleared, Archive intact). The reset pinhole did not
help; that part is not explained and is `[UNVERIFIED]` as a hardware or power-state effect.

Reproduced in CEmu on the device build with the same prompt (`find the antiderivative of (x^2-1)/(x^4+1)`): after the
CAS result the program fed every token of the result text back through the model with no progress update and no key
check. One model step takes about 2.7 emulated seconds, the result is up to 48 tokens, and the old build had not
finished after 900 emulated seconds.

Fix in `calc/infer_stage3_chat/src/main.c`:
- `generation_stage_was_cancelled()` polls CLEAR and redraws progress in the result-feed loop and the retry replay.
- In STE and STEP modes a text result longer than 16 tokens is shown and the turn ends (no feed-back).
- After the fix the same prompt in 4H mode finishes in 95.5 emulated seconds `[CEmu-ti84ce-os5.8.2]`.
Rule for new code: any loop that runs more than a few model steps must poll CLEAR and show progress.

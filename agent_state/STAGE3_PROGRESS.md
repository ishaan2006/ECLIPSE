# Stage 3 progress

2026-12-04 S3-T24 shared result layout: direct and generated tools use pixel-measured rows. Both upload variants are current. [host] 2,621 fast tests passed. [CEmu-standin-rom] The two builds produced identical result screens for the reported integral. See build/S3-T24/math-layout/.
Updated: 2026-12-04
Current task: S3-T24 Gemini handoff complete on s3-eclchat-stackfix-speedup.
Background jobs: No local training jobs launched. Colab eclipse-bal finished with BAL_PIPELINE_DONE.
Data lane: This handoff reused train_v2_merged.jsonl and the existing held-out sets.

## December 4 handoff
- Phrase-based CAS dispatch and up to two retries implemented. Each retry replays the context through the original opening token.
- [host] 2,620 fast tests passed on the active branch. Isolated main stopped at 16 existing Ruff errors.
- [host-int] Balanced candidate improved CAS/LinAlg (19/30 to 26/30) and unseen cases (42/60 to 45/60). Greedy follow-ups fell (38/42 to 34/42). The bundle retains the incumbent.
- [CEmu-standin-rom] “differentiate x” returned 1 through CAS with zero neural steps. A separate prompt completed a reply. Eleven full model-step entries averaged 2.711 emulated seconds between entries.
- Device bundle: build/ECLCHAT_UPLOAD/, 19 transfer files, 960,902 bytes, 16/42 modeled archive sectors.
- This handoff did not run the full S3-T23 gate or S3-T24 transcript acceptance.

## November 18 checkpoint (historical)
- S3-T21 (Pack AppVars):
  - Packed 4.4 MB integer student IR into 38 continuous grouped INT4 AppVars (`S3W00`..`S3W37`) + `S3TAB` (2.47 MB).
  - Usable sectors: **38 / 42 Flash sectors** (comfortably within Flash budget).
  - Unpack round-trip parity verified bit-exact.
- S3-T22 (Calculator Inference Program `ECLCHAT`):
  - Built portable C integer core (`stage3_model.c` & `stage3_archive_loader.c`) matching Python integer reference bit-exact (0 max difference).
  - Integrated 4 OpenEvolve optimized components:
    1. eZ80 Matmul / minGRU kernel (9,687 ticks).
    2. C `<calc>` parser (`stage3_calc_eval.c`, 7,034 bytes, 311/311 vectors passing).
    3. Numeric Services CAS (`numeric_services.c`, 5,387 bytes, GCD, fractions, 2x2 linear solver).
    4. Softkey Autocomplete engine (`stage3_autocomplete.c`, 13.2x faster).
  - Redesigned with Cabri Jr-inspired sleek, sharp GUI:
    - 320x240 native LCD direct VRAM rendering + small font (zero LibLoad dependencies).
    - Dark midnight header with sharp rectangular `(STE)` and `(A)` mode badges.
    - Live animated loading spinner (`GEN |`, `/`, `-`, `\`) and glowing cobalt progress bar during token generation.
    - Hardware run indicator enabled during inference.
    - MathPrint / `ALPHA + F2` style 5 connected function tabs (`[F1:Y=]`, `[F2:WIN]`, etc.) with zero overlap.
  - Successfully built both targets with CEdev with ZX7 compression (20 KB):
    - Zero-dependency standalone build: `calc/infer_stage3_chat/bin/ECLCHAT.8xp` (20,479 bytes).
    - Device build: `calc/infer_stage3_chat/bin_device/ECLCHAT.8xp` (20,658 bytes).
    - Integrated on-device SentencePiece integer BPE encoder (`stage3_bpe_encoder.c`) using `S3TKN`.
    - Made autocomplete fully case-insensitive with lowercase keyboard mapping (`alpha_for_key` produces `a-z`).
    - Removed OS run indicator ISR (`os_RunIndicOn`) that crashed 16bpp direct LCD controller mode.
    - Set full 48 MHz CPU hardware mode (`boot_Set48MHzMode`) and disabled APD (`os_DisableAPD`).
- S3-T25 (Device Bundle):
  - Packaged complete bundle at `build/stage3_device_bundle/` (42 files + libload folder).
  - Total Flash sectors: **40 / 42 sectors** (fits safely in Flash ROM).
- Unit Tests: 566 tests passing cleanly across test suite; ruff clean.

## Next Tasks
1. H014 / S3-T27: Physical calculator upload and verification.
2. S3-T26: Stage 3 write-up draft in `docs/STAGE3_RESULTS.md`.

## Open problems
- Physical calculator upload and run pending human queue item H014.

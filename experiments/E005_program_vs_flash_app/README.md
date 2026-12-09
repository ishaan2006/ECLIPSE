# E005: kernel as a RAM program vs a flash App

Status: ABANDONED for the emulator path on the stand-in ROM (see conclusions.md). No timing numbers exist for this
experiment. Nothing here is a device number.

Question: does the same kernel cost the same cycles as a normal RAM program (.8xp) and as a toolchain flash App
(.8ek, APPLICATION=YES)? Hypothesis: `hypothesis.md`.

What was tried (one attempt, timeboxed):
1. Built BENCHLAY (E004 layer kernel) with APPLICATION=YES. CEdev/meta/makefile.mk produces `BENCHAPP.8ek`
   (3619 bytes). Build OK.
2. Sent it to the stand-in ROM with the runner (`--send calc/.../BENCHAPP.8ek`, plus the archive ECLAY). The runner's
   send-file command answered OK, then the transfer failed inside the emulator:
   `D-USB error 0x002C (invalid certificate)` (raw/cemu_stderr_app_transfer.log). The program never ran
   (raw/timeout_screen_app_transfer.png shows the calculator after the timeout).

Why this stops the experiment: TI-OS rejects the unsigned App certificate. The only known way to install an unsigned
App is a jailbreak (arTIfiCE v2.1 or v3). DECISIONS.md (2026-11-10) already records that arTIfiCE v2.1 covers OS 5.5 to
5.8.4 and v3 covers 5.8.5, so neither applies to the OS 5.3 stand-in ROM. The timebox was used for this one attempt.
Installing unsigned Apps is not pursued further. The App build was reverted from calc/bench_layer_weight_regions/makefile
(dead code without an install path, manual rule 4.5). The build command is in conclusions.md if it is ever needed again.

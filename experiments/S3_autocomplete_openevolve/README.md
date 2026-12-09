# S3_autocomplete_openevolve: OpenEvolve (Opus) on the S3AUTO softkey dictionary lookup

Run (2026-11-18): `.venv/bin/openevolve-run experiments/S3_autocomplete_openevolve/initial_program.c experiments/S3_autocomplete_openevolve/evaluator.py -c experiments/S3_autocomplete_openevolve/config_opus.yaml --iterations 15`

## Evaluator fixes made before the run
- The old evaluator only built the program and scored by size. It reported `bit_exact: True` without running any case.
  It now builds each candidate in its own folder, runs it in CEmu (OS 5.8.2 ROM, arTIfiCE state), and requires
  mismatch_count == 0 plus both manifest FNV-1a hashes. A broken candidate (stops at 4 matches) scores 0 (checked).
- main.c (and initial_program.c) now records `lookup_cycles`: Timer 2 at 48 MHz, summed over the 100 lookup calls.
- Score = 0.7 * 96,895,487 / lookup_cycles + 0.3 * 3,922 / binary_bytes. Reported: `linear_scan_loops`, a count of
  loops bounded by EXPECTED_WORD_COUNT in the EVOLVE block.

## Results [CEmu-ti84ce-os5.8.2]
Run in three parts: iterations 1 (run_opus.log), 2-12 (run_opus_resume.log, from checkpoint_1), and 13-15
(run_opus_resume2.log, from checkpoint_15). Iterations 2 and 13-15 of the first attempts failed because `claude -p`
exited 1 (sign-in / usage limit); those iterations were re-run. Every generated candidate passed 100/100 cases.

| Iteration | lookup_cycles | vs baseline | .8xp bytes | regex loop count |
|---|---|---|---|---|
| baseline | 96,895,487 | 1.0x | 3,922 | 2 |
| 1 | 7,367,904 | 13.2x | 4,086 | 1 |
| 2 | 14,804,451 | 6.5x | 4,460 | 1 |
| 3 | 8,119,336 | 11.9x | 4,486 | 1 |
| 4 | 5,063,600 | 19.1x | 4,134 | 1 |
| 5 | 22,272,832 | 4.4x | 5,039 | 1 |
| 6 | 6,191,577 | 15.6x | 4,642 | 1 |
| 7 | 6,064,446 | 16.0x | 3,801 | 0 |
| 8 | 5,324,968 | 18.2x | 4,473 | 1 |
| 9 | 6,116,774 | 15.8x | 3,870 | 0 |
| 10 | 7,270,144 | 13.3x | 4,385 | 0 |
| 11 | 5,722,290 | 16.9x | **3,569** (-353) | 0 |
| 12 | 5,477,137 | 17.7x | 4,579 | 0 |
| 13 | 5,064,566 | 19.1x | 4,119 | 1 |
| 14 | 5,977,066 | 16.2x | 4,065 | 0 |
| **15** | **4,059,692** | **23.9x** | 4,058 (+136) | 0 |

Linear flash scans: the baseline scans up to 2,500 flash records per lookup (prefix scan, then exact-match scan).
Every candidate replaces this with a first-byte chain index whose chains keep frequency order, so results equal a
linear scan's. The index is built once, inside the first timed lookup call (main() is fixed, so the build cost is
counted). The regex "loop count" misses the `do ... while (--node)` build loop, so a 0 still means one 2,500-word
pass at index build. No candidate scans the dictionary per lookup.

Kept programs (reviewed by hand, both 100/100 in CEmu, re-run twice with identical cycles):
- `best_opus_final.c` (iteration 15, best score 16.9973): chain index plus RAM copies of each word's length and second
  byte, so most chain nodes are rejected without reading flash. Static RAM about 10.5 KB (512 + 2,501 x 4 bytes).
- `smallest_opus_iter11.c` (iteration 11): chain index only, 24-bit links, about 8.3 KB static RAM, 3,569 bytes.
- `best_opus_iter1.c`: first improvement, kept for history.

Not adopted into calc/stage3_autocomplete yet. Before adopting, check the extra BSS against the S3 RAM budget,
and record a [device] run.

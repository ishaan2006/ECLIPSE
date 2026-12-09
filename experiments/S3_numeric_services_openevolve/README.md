# S3 Numeric Services OpenEvolve (Sonnet)

Question: can OpenEvolve with Claude Sonnet shrink `calc/numeric_services/src/numeric_services.c`
(S3NUMSVC.8xp) while keeping every host CAS unit test passing? The prompt asked for a division-free
binary GCD in `gcd24`, fewer divisions in the rational cross-cancel routines, and CORDIC tuning.

## Setup
- Seed: `initial_program.c` (Euclid `%` GCD), 5,387 bytes.
- Evaluator: `evaluator.py` builds with CEdev (binary size), then compiles with host clang against
  `calc/numeric_services/host_test_runner.c` and runs the CAS tests. Score = 10000 / binary_bytes.
  It measures size only. It does not measure cycles or count divisions.
- Config: `config_sonnet.yaml`, 15 iterations, `max_budget_usd: 5.0` (without it the claude_code
  provider passes `None` and every iteration fails, as in the S3_calc_parser run).

Reproduce:
    .venv/bin/openevolve-run experiments/S3_numeric_services_openevolve/initial_program.c \
      experiments/S3_numeric_services_openevolve/evaluator.py \
      -c experiments/S3_numeric_services_openevolve/config_sonnet.yaml --iterations 15

## Result (2026-11-18, `run_sonnet.log`)
- 15 iterations: 14 candidates passed the host tests, 1 failed to build (undeclared helper).
- **No candidate beat the seed.** Best stays the 5,387-byte baseline.
- Binary GCD: all 14 passing candidates replaced `%` with a shift-and-subtract binary GCD. Every one
  was larger (5,641 to 6,279 bytes). The smallest is kept as `best_binary_gcd_sonnet_iter3.c` (5,641 bytes, +254).
- CORDIC: 4 candidates replaced `d * (y >> i)` with branches. None improved size.

## Caveats
- Size is the only objective, so a division-free GCD is penalised even if it is faster on the eZ80
  (no hardware divide: `%` calls a 32-bit library routine). Cycle counts were not measured.
- `best_binary_gcd_sonnet_iter3.c` uses `unsigned` for the GCD operands. That is 24-bit on the eZ80
  but 32-bit on the host, so int32 inputs with |value| >= 2^23 pass the host tests but would truncate
  on the calculator. Do not adopt it without a calculator-side (CEmu) test.

Status: concluded; baseline kept; `calc/numeric_services/src/numeric_services.c` unchanged.

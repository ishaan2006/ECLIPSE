# S3_calc_parser_openevolve: shrink the S3CALC integer parser with OpenEvolve (Sonnet)

Question: can OpenEvolve make `calc/stage3_calc_test` smaller while keeping all 311 golden vectors bit-exact?

Run (2026-11-18): `.venv/bin/openevolve-run experiments/S3_calc_parser_openevolve/initial_program.c experiments/S3_calc_parser_openevolve/evaluator.py -c experiments/S3_calc_parser_openevolve/config_sonnet.yaml --iterations 15`

## Evaluator fixes made before the run
- The original evaluator linked `eclipse_result_block.c` on the host, which fails (`ti/getcsc.h`), and then skipped
  verification while still reporting `bit_exact: True`. It now links `host_result_block_stub.c`, and any
  host build failure or `calc_mism != 0` / `calc_count != 311` scores 0. Checked: a deliberately broken candidate
  is rejected with `calc_mism=101`.
- `config_sonnet.yaml` lacked `max_budget_usd`, so the claude_code provider passed `--max-budget-usd None` and all
  15 iterations failed (`run_sonnet_failed_no_budget.log`). Added `max_budget_usd: 5.0`, as in S3_k1_dense_kernel.

## Results
| Iteration | .8xp bytes | Change |
|---|---|---|
| baseline | 7,220 | |
| 1 | 7,106 | -114 |
| 2 | 7,051 | -169 |
| 3 | 7,106 | -114 |
| 4 | 7,046 | -174 |
| 5 | 7,076 | -144 |
| 6 | 7,046 | -174 |
| 7 | 7,076 | -144 |
| **8** | **7,034** | **-186 (-2.6%)** |
| 9 | 7,076 | -144 |
| 10 | 7,034 | -186 |
| 11 | (rejected: edits outside EVOLVE-BLOCK) | |
| 12 | 7,039 | -181 |
| 13 | 7,076 | -144 |
| 14 | 7,034 | -186 |
| 15 | 7,095 | -125 |

All 14 generated candidates passed the 311 vectors on the host.
Best (`best_sonnet_iter8.c`): 311/311, `calc_mism=0`, in CEmu [CEmu] (ROM OS 5.8.2, arTIfiCE state), baseline also 311/311.
Change: the duplicated digit loop is factored into `parse_digits()`, `isdigit` is replaced by a range check, and a
redundant `skip_spaces()` is dropped. The 311 vector strings are compiled into the same binary, so most of the
7 KB is fixed data and the parser-only reduction is larger than 2.6% in relative terms.

Not done: the evolved parser is not copied into `calc/stage3_calc_test/src/main.c`. No device run [device].

# E031 conclusions: Stage 3 architecture bake-off (`pure_attention` vs `hybrid` vs `pure_recurrent`, `[host]` / `[ESTIMATE]`)

| Arm | Parameters `[host]` | Est. ticks/token `[ESTIMATE]` | Bot-token loss (nats) `[host]` | Story val loss (nats) `[host]` | Name recall `[host]` | `<end>` rate `[host]` | 4-gram rep rate `[host]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pure_attention` | 4,077,824 | 81,595.2 | 2.1365 | 4.4985 | 0.9167 | 0.8889 | 0.1778 |
| `hybrid` | 4,405,504 | 107,040.2 | 1.6961 | 4.1286 | 0.9167 | 0.8889 | 0.1111 |
| `pure_recurrent` | 4,471,040 | 112,129.2 | 1.6861 | 4.1051 | 0.9167 | 1.0000 | 0.0000 |

## Hypothesis evaluation

1. **Prediction 1 (`hybrid` bot-token loss at least 1% lower than `pure_recurrent`, or within 2% of `pure_attention` at lower full-window cost): FALSIFIED in part, HOLDS against `pure_attention`.**
   - `hybrid` (1.6961 nats) is **20.6% lower** than `pure_attention` (2.1365 nats), easily beating `pure_attention`.
   - However, `pure_recurrent` (1.6861 nats) is slightly lower than `hybrid` by 0.0100 nats (0.59% relative), so `hybrid` is not >=1% lower than `pure_recurrent`.
2. **Prediction 2 (attention-containing arms exceed `pure_recurrent` on name/number recall by >=8 percentage points): FALSIFIED.**
   - All three arms achieved `0.9167` (11/12) on the held-out recall set under the combined free-running + teacher-forced top-5 recall check. At a 128-token context length, the 6-layer minGRU state retained the first-turn number/name cues as well as the attention arms.
3. **Prediction 3 (all three arms emit `<end>` within 45 generated tokens on >=70% of held-out prompts): HOLDS.**
   - `pure_attention` achieved `88.89%`, `hybrid` achieved `88.89%`, and `pure_recurrent` achieved `100.0%` `<end>` completion within 45 tokens, all well above the 70% threshold.

## Winner selection (`docs/STAGE3_RUNBOOK.md` S3-T16 rule)

- Lowest bot-token loss is `pure_recurrent` (`1.686108` nats).
- `hybrid` (`1.696108` nats) is within **0.59%** of `pure_recurrent` (well inside the **2%** tie-break band: `1.696108 <= 1.686119 * 1.02 = 1.719841`), has identical name recall (`0.9167`, 0 points below the best arm), and has **fewer estimated ticks per token** (`107,040.2` vs `112,129.2` `[ESTIMATE]`, and 65 KB smaller weight footprint).
- Therefore, by the preregistered S3-T16 decision rule ("If within 2%, prefer the arm with fewer estimated cycles"), **`hybrid` (hybrid recurrent-attention model with mixture of experts)** is the E031 winner and proceeds to `S3-T17` (`E032` add-ons and controls).

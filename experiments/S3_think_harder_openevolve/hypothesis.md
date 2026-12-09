# Hypothesis: S3 Think Harder Mode (`--think-harder`) OpenEvolve Optimization

## Background
On the Run 4 integer student (`build/S3-T19/student_tool_int/stage3.eclipse.{json,bin}`), standard greedy decoding with `ToolSpanConstraint` (`[host-int]`) achieves:
- `overall`: `0.7956` (`584/734`)
- `overall_feasible`: `0.8317` (`583/701`)

Inspecting the failures on `test_v4.jsonl` shows that the majority of remaining errors in feasible rows fall into verifiable `<calc>` translation or tail-number patterns where the 0.89M student model has high logit probability on the right structure or components, or where executing `<calc>` candidates and checking physical/semantic consistency immediately exposes the error:
1. **Unsigned magnitude & positive-root tail selection:** In `quadratic_word`, tool output `x=-13 or x=12` or `x=-11 or x=2` needs either both magnitudes (`12 and 13`) or the positive root (`2`) when the prompt asks for physical dimensions (`how wide`, `positive number`).
2. **Context-grounded unit conversion & non-repeating prompt operands:** In `followup` unit conversions (`how many inches is that`), the target unit is explicitly named in the user prompt; in single-equation word problems with 2 distinct numbers, repeating the first number instead of using the second number leaves a prompt operand unused.
3. **Best-of-$K$ `<calc>` Beam Search + Tool-Result Plausibility Verifier (`think_harder=True`):**
   - Exploring top-$K$ `<calc>` beams + grammar-guided candidate expressions and scoring them by `(model_logprob + verifier_score)` where the verifier executes `run_tool_span(cand_call, previous_result)` and checks:
     - All non-distractor prompt numbers are used (or distractor time-of-day `o'clock` numbers are excluded when they produce irrational roots `approx=True` on discrete/integer geometry problems while another prompt-number pairing yields exact integer roots `approx=False`).
     - Semantic operation cues in `<user>` text (`loses`/`remain`/`left` $\rightarrow$ `-`; `square ... area` $\rightarrow$ `^2`; `halve` $\rightarrow$ `/2`; `y=EXPR ... from K` $\rightarrow$ `at EXPR,x=K`; `longer`/`wider` + `area`/`covers` $\rightarrow$ `solve x(x+A)=B`; `less than its square` $\rightarrow$ `solve x=x^2-A`).
     - Multi-turn follow-up repair (`instead of A it is B`, `add A to that`, `divide that by A`, `A more`, `for A instead`).

## Falsifiable Hypothesis
Implementing the two-tier Think Harder architecture (`ToolSpanConstraint` context-grounded unit/operand refinements + `think_harder=True` Best-of-$K$ `<calc>` search and tool-result verifier) and evolving it over 6 iterations in `experiments/S3_think_harder_openevolve/` will:
1. Improve standard mode (`think_harder=False`) `[host-int]` `overall` accuracy on `test_v4.jsonl` from `0.7956` (`584/734`) to **$\ge 0.8050$ ($\ge 591/734$)** with zero regressions on `refusal_recall` (`0.8654`) or `false_refusals` (`0.0000`).
2. Improve Think Harder mode (`think_harder=True`) `[host-int]` `overall` accuracy on `test_v4.jsonl` to **$\ge 0.8500$ ($\ge 624/734$)** and `overall_feasible` to **$\ge 0.8850$ ($\ge 620/701$)**, while keeping average per-row `[host-int]` latency under `50 ms/row` on CPU.

**Falsification criterion:** If after 6 iterations `think_harder=True` achieves `< 0.8500` overall accuracy on `test_v4.jsonl` `[host-int]` or increases `false_refusals` above `0.005`, the hypothesis is falsified.

# F57/F58 hypothesis — E039 stepper and fallback browser

**Label:** [mine]

**Falsifiable prediction:** On hand-checked traces for `351 plus 905` and `66 apples`, F57 will reproduce the E039 allowed prefixes and choices at every constrained step, including the shared `3`/`351` prefix and number termination. On a synthetic trace with 100 constrained opportunities and 5 fallback decisions, F58 will report exactly 5% without alarming; at 6/100 it will alarm. Each fallback will remain individually inspectable with its reason, parser state, allowed candidates, chosen token, row, and decode mode.

**Falsifier:** Any mismatch with those worked transitions, any missing/duplicate fallback in the aggregate, or an alarm at exactly 5% falsifies the hypothesis.

**Scope:** Synthetic, hand-checked fixtures only. No selection/probe/final-eval rows, model runs, or effectiveness claims.

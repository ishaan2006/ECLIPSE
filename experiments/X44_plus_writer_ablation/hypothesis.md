# X44 hypothesis: ablate the top writers of "+" and measure P("+")

Label: [host]. Checkpoint build/S3-T19b/student_best.pt, 133 selection rows, device mps. No training.

## Setup
Target positions: teacher-forced gold sequences (prompt + gold reply through `</calc>`); positions where the gold next
token is the "+" piece inside the `<calc>` expression. Measure P("+") (softmax over the 1024-way logits at the position
before it) before and after ablation.
Writers: every neuron of every routed bank (6 layers x 4 experts x 256 hidden units), scored by direct writer score =
(down-projection column of the neuron, dequantised) dotted with the effective head row for "+" (class_head row of its
class plus token_head row, final norm gain applied). Top-K by score. Ablation: zero those hidden values (pre-hook on
down projection, all positions, the intervention style of tools/ffn_observatory/interventions.py).
Control: K randomly chosen neurons (10 draws, seed 20261114) from the same pool of banks.
K in {5, 20}.

## Prediction
Direct-alignment ranking finds causal writers: ablating the top 20 reduces mean P("+") at the "+" positions by at least
30% relative, and the random-20 control mean reduction is below 10% relative.

## Falsifying numbers
- Falsified if top-20 relative drop in mean P("+") is below 10%, or if it is not at least 15 percentage points larger
  than the mean random-20 control drop.
Also reported (no prediction): top-5 drop, and mean change of P(gold) at non-"+" gold positions in the same rows.

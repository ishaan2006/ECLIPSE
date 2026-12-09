# X44 conclusions [host]

- Only 18 gold "+" positions (piece id 997) exist in the 133 selection rows' expression spans; baseline mean P("+") = 0.7095, baseline mean P(gold) at other expression positions = 0.8689.
- Top-20 direct writers (all layers, all experts): mean P("+") 0.5733, relative drop 0.192. Random-20 control (10 draws): relative drop 0.0156. Top-5: drop 0.130 vs random-5 0.0107.
- Prediction (top-20 drop >= 30% and control < 10%): the 30% part MISSED (0.192); control part held.
- Falsifier (top-20 drop < 10%, or gap to control < 15 points): NOT triggered. Gap is 17.6 points. Verdict: direct alignment finds some causal writers (about 12x the random effect) but they explain a minority of the "+" evidence; the 30% prediction was too strong.
- Non-"+" positions barely move (-0.17% relative for top-20), so the ablation is specific.
- Caveats: n = 18 positions, one checkpoint, teacher-forced gold history, ablation at all positions, writer score ignores later layers and the final norm scale. tools/ffn_observatory/interventions.model_state_digest raises on 0-dim int buffers (frozen_shift) with this checkpoint; this script uses a local reshape-based digest, and the tool bug is unfixed.

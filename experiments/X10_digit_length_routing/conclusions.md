# X10 conclusions [host]

Routing part of the hypothesis: confirmed. Saturation part: falsified. The prediction was a conjunction, so overall it is half wrong.

- Expert-share TV(1-digit vs 5-digit) exceeds 2x the split-half noise floor in 5 of 6 layers: layer 0 0.199 (floor 0.029), layer 1 0.096 (0.034), layer 3 0.193 (0.033), layer 4 0.103 (0.022), layer 5 0.135 (0.012). Layer 2 does not (0.060 vs floor 0.040).
- Saturation rate (saturation_count / activation_count) is about 1.0 in layers 1 to 5 at every length (identical at 1 and 5 digits) and 0.922 vs 0.926 in layer 0. Nothing exceeds the noise floor. The saturation counter appears pinned near 1 for active neurons, so it cannot show a length effect here; I did not investigate why.
- Per-length values and adjacent-length TVs are in `summary.json`.
- Replies were often wrong at every length (for example `2 + 4` gives `<calc>24*4</calc>`, 5-digit numbers lose digits). Digit drops on long numbers are visible in the stored sample replies but not scored. The routing shift is therefore a mix of "longer input" and "different kind of error"; this design cannot separate them.
- n=20 prompts per length, one set per length, 10 per half for the floor: small, a lead.

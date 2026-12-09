# X09 hypothesis: does wording change the route? [host]

## Question
Does wording/phrasing ("plus", "+", "added to") change expert routing across layers?

## Planned change
Evaluate three phrasing arms on 20 identical arithmetic operand pairs:
- Arm A: "A plus B"
- Arm B: "A + B"
- Arm C: "A added to B"
Each prompt is decoded with shipped unconstrained greedy decoding and collected via the observatory.

## Prediction
Surface wording changes initial token routing in layer 0 (TV > 0.10 between phrasing arms in layer 0), but the effect attenuates in deep layers (layers 4 and 5 TV < 0.05 across phrasing pairs).

## Falsifying number
Falsified if layer 0 routing TV is < 0.03 between any pair of phrasing arms (wording causes no routing difference), or if layer 5 routing TV exceeds 0.20 (surface phrasing dominates deep arithmetic processing).

## Baseline & Checkpoint
Shipped student checkpoint `build/S3-T19b/student_best.pt`. Shipped unconstrained decode mode.

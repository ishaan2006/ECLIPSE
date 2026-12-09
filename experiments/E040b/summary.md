# E040b summary

- Outcome: drop the aligned token-weight treatment. Its best checkpoint was the unchanged E039 constrained shipped incumbent at 111/133 [host].
- Treatment: 300 iterations, n=3, floor 0.2, 0.25x E036 learning rate, shifts frozen. Correct rows at iterations 0/50/100/150/200/250/300: 111, 103, 104, 105, 108, 110, 106/133 [host].
- Treatment paired gate: b=0, c=0, net=0, p=1.0; fail [host].
- Size-matched shuffled control: same schedule and data order, with the per-update active token weights shuffled. Correct rows: 111, 100, 102, 109, 110, 115, 112/133 [host]. Best: 115/133 at step 250 [host].
- Control paired gate vs E039: b=8, c=4, net=4, p=0.193848; fail [host]. Against aligned treatment: control b=8, c=4, net=4, p=0.193848 [host].
- Selected treatment drift: 45-token loss 3.781970 (limit 3.858), story loss 4.155658 (limit 4.239). Selected weights equal E039; syntax guard and overfit monitor are inherited. No probe or 150-row eval was opened.
- Non-winning checkpoints did not trigger a final-candidate eval or probe audit.
- TTT-Discover bucket softmax arm: not run.
- An initial preflight decoder used an empty constant set and scored 55/133 [host]; it was stopped before training, retained as `preflight_invalid_constant_set.log`, and excluded from all results. The valid run then used the exact E039 constant set and reproduced 111/133 [host] at iteration 0.

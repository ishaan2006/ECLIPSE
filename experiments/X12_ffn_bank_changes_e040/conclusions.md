# X12 conclusions [host]

Hypothesis: half falsified. Concentration prediction held; routing prediction (TV < 0.05 in every layer) was falsified.

Checkpoints found: `build/E040a/attempt02/step_250.pt` and `step_300.pt`; `build/E040b/candidate.pt`; `build/E040b/random_control/candidate.pt`. All exist (searched `build/E040a`, `build/E040b`). All compared on the same 133 teacher-forced sequences.

| checkpoint | relative L2 change, all expert weights | top-3 units' share of squared change | routing TV vs student, per layer max | neurons whose activation count changed (of 6144) | silent neurons (student: 2) |
|---|---|---|---|---|---|
| E040a step 250 | 0.0468 | 0.197 | 0.054 (layer 1: 0.054, layer 4: 0.048) | 5919 | 15 |
| E040a step 300 | 0.0471 | 0.197 | 0.054 (layer 4) | 5905 | 11 |
| E040b candidate | 0.0 | n/a | 0.0 | 0 | 2 |
| E040b shuffled control | 0.0473 | 0.187 | 0.054 (layer 4) | 5933 | 7 |

- E040b `candidate.pt` has weights identical to the shipped student (confirmed with torch.equal on all 144 state-dict entries; matches the E040b summary line "selected weights equal E039"). So the treatment checkpoint changed nothing.
- E040a and the E040b shuffled control moved the weights by the same amount (about 4.7% relative L2) and in the same units: the three most-changed units are layer5/expert2, layer0/expert3 and layer0/expert1 (E040a) and layer5/expert2, layer0/expert1, layer0/expert0 (control). Top-3 share is 0.19 to 0.20 (uniform for 3 of 24 would be 0.125), so the change is diffuse: concentration condition not falsified.
- Routers moved 3% to 6% relative L2 per layer. Routing TV vs student reached 0.054 in at least one layer for E040a and for the control, just above the 0.05 line (kill criterion tripped, narrowly), and is not specific to E040a: the control shows the same size.
- Nearly every neuron's activation count changed (about 5900 of 6144), including in the control, so small-learning-rate fine-tuning alters activations everywhere; this says nothing about which change is useful. Silent neurons rose from 2 to 7 to 15.
- Accuracies are quoted from those experiments' summaries (E040a best 107/133, control best 115/133 at step 250 in constrained mode), not re-measured here.
- Weight-change comparison used up+down weights per expert; frozen shifts and non-FFN weights were not compared.

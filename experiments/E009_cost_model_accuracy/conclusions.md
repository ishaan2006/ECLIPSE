# E009 conclusions

Five held-out 256-input networks (4,256 to 18,752 MACs), each compiled by compiler/eclipse_compile.py and run in
CEmu on 1000 MNIST images. Every run is bit-exact (0 mismatches) against the host integer reference.

| network | predicted (model) | measured median (CEmu-standin-rom) | error |
| --- | --- | --- | --- |
| h1 256-16-10 | 2,733,226 | 2,757,155 | -0.87 % |
| h2 256-32-10 | 5,436,033 | 5,506,412 | -1.28 % |
| h3 256-40-40-10 | 7,906,910 | 7,985,829 | -0.99 % |
| h4 256-48-24-10 | 8,780,590 | 8,886,268 | -1.19 % |
| h5 256-64-32-10 | 12,016,608 | 12,167,510 | -1.24 % |

- Prediction 1 holds: MAPE 1.11 %, against the 15 % G4 threshold. The model is a little low on every network
  (the cause is probably the requantization term, which is fitted on one point).
- Prediction 2 holds: largest error 1.28 %.
- Prediction 3 is FALSIFIED: the error does not grow for the smallest network (h1 is -0.87 %, the best of the five).
  The per-output requantization term is a small part of the cost at these sizes.

Caveats, which limit what this shows:
- Only one kernel is covered: plain-C dense INT8 with weights in archived flash. The held-out networks change the
  shapes, not the kernel. The result says nothing about the MLT kernel (rung 3), the zero-point kernel (rung 2) or
  ternary kernels.
- The output layer uses kernel 2 (no requantization). The model charges requantization for every output. The
  difference is inside the 1 % error, so it cannot be seen with these five networks.
- The constants were fitted on the MNIST inference (E006 rung 1). E009 reuses them without refitting, and the
  E004 single-layer point (7.3 %) is consistent with that. This is evidence for the model's shape scaling, not
  for other kernels.
- All numbers come from the stand-in ROM in CEmu. The real calculator (OS 5.8.5, Python edition) may differ.
  The device runs are human-queue items (H008, H009 cover the MNIST programs; no held-out device run is queued).

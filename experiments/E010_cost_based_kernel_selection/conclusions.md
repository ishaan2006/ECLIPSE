# E010 conclusions

On the MNIST MLP, the selector that can use only the cost model picks plain C: 13,485,088 cycles per inference.
The best measured kernel is the MLT assembly rung at 2,961,364 cycles. The selection is 4.55 times slower.

- Predictions 1 and 3 hold, and both say the same thing: the selector does not beat the best fixed kernel on cycles.
- Prediction 2 holds: the model predicts plain C at 13,590,688 (+0.78 % against the measurement), within the
  2 % limit. That agreement comes from one fitted point, and E009 shows the same accuracy for other shapes.

Why the selection fails: the model covers one kernel only. A selector can only choose among kernels it can predict,
so it cannot find the 4.55x faster rung. The experiment does not show that cost-based selection is useless. It shows
that the current compiler cannot make the choice that matters, because the faster kernels are not modelled.

What would change this: measure rung 2 (zero-point) and rung 3 (MLT) per layer shape and store them as a measured
table, which is the G4 fallback in ECLIPSE_AGENT.md section 13 (measured autotuning tables). That work is a new task
(P4-T10). A cycle model for the MLT kernel (flash and register behaviour) is the other route, but it is harder to
validate.

Not measured here: energy, RAM footprint of the selection, and the calculator. Everything is [CEmu-standin-rom].

## P4-T10 update (measured table, CEmu-standin-rom)

The model-only selection above is superseded by the measured selection (P4-T10.3 and P4-T10.4):

- Measured table: experiments in measured_kernel_table.csv and conclusions_measured_kernel_table.md. MLT is the fastest
  kernel on all 14 layer shapes (MLT speedup over plain C 3.53 to 5.64; zero-point 0.3 % to 2.6 % faster than plain).
- Selection with the measured table (results_measured_selection.csv, summary_measured_selection.md): the per-layer
  choice is MLT on every layer, so each network's selected total equals its best fixed kernel (ratio 1.0000).
- G4 criterion "compiler beats the best fixed format on at least one objective": UNMET on cycles. Only the three
  INT8 dense kernels were compared, and the only objective tested is cycles. Other objectives (weight bytes, RAM,
  accuracy) are not evaluated here.
- Ladder totals differ from E006 network totals by 7 % (plain) and 11 % (MLT); cause not identified (see
  conclusions_measured_kernel_table.md, limits). Absolute ladder totals are not network times.

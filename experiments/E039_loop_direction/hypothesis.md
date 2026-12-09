# E039 hypothesis [host]

The student’s counterfactual `strip929` loop behavior has a localized MLP direction that can be reduced by an INT8 down-projection edit at the frozen shift. At least one edit configuration will improve paired expression answers on the fixed 133-row selection split and pass all no-regression checks.

The experiment is falsified unless one candidate satisfies every condition below:

- Paired `b - c >= 5` selection rows against unedited v2, where `b` is wrong-to-right and `c` is right-to-wrong.
- One-sided exact sign test `p < 0.1` for the paired answer improvement against v2.
- Old 45-token eval loss `<= 3.858`.
- Story validation loss `<= 4.239`.
- `<calc>` syntax validity `>= 98%`.
- No INT8 code clamps during the frozen-shift edit.

Select configurations on the 133-row selection split only. Run the 150-row arithmetic eval and old eval only once for the winning configuration. No training is part of E039.

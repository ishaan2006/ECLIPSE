# X38 hypothesis: clamp loss against correctness [host]
Question: Does activation overshoot above 255 predict errors?
Prediction: Overshoot above 255 is widespread but does not strongly differentiate correct from failing rows (mean overshoot difference < 50.0).
Falsified if: Failing tokens have > 100.0 higher overshoot than correct tokens.

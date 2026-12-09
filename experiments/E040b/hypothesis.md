# E040b: aTTT n-gram token damping, floor 0.2

Label: [host]. The incumbent is E039 constrained shipped mode; its verdict is `keep` in `experiments/E039_drift_guard/verdict.md`. This arm changes only the student token loss weights. It uses n=3, `w=max(0.2, 1/(1+f))`, where `f` counts exact target n-grams in earlier training updates only. Shifts remain frozen throughout. Training budget is 300 iterations at 0.25x the E036 student peak learning rate, with the E036 data mixture and 70%+ replay. Selection is every 50 iterations on the 133 selection rows in E039 constrained shipped mode. The 150-row eval and probe split are not read for selection.

[paper: 06] aTTT motivates reducing weight on repeated n-grams. [mine] The fixed floor, n=3, and application to prior batches are this experiment's adaptation. The separate TTT-Discover bucket arm is omitted from this run so the result isolates one change.

## Prediction

[mine] Repeated formatting and operator tokens are damped while less frequent arithmetic answer tokens retain larger relative influence. Predict a modest improvement of at least 5 correct rows over the paired incumbent at a selected checkpoint, with one-sided exact sign-test p < 0.1, and no drift or overfit monitor trip.

## Falsification and keep rule

The prediction is falsified if the best 50-step checkpoint does not achieve b-c >= 5 and p < 0.1 against the incumbent, or if the drift guard or overfit monitor fails. Keep only if all gates pass. Any unmeasured outcome remains unreported; no 150-row result is used.

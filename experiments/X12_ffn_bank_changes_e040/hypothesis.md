# X12 hypothesis: what did the E040a and E040b fine-tunes change inside the FFN banks?

## Planned change
No training. Checkpoints compared with the shipped student (`build/S3-T19b/student_best.pt`): E040a best scheduled
checkpoint (`build/E040a/attempt02/step_250.pt`), E040a final (`step_300.pt`), E040b treatment (`build/E040b/candidate.pt`)
and E040b shuffled control (`build/E040b/random_control/candidate.pt`). Two measurements. (1) FFN weight change: relative
L2 change per layer and expert (and anchor) parameter tensor. (2) Activation change: all 133 selection rows are fed to
every checkpoint as the SAME fixed token sequences (the shipped student's greedy replies, O1 records), one observatory
collect per checkpoint, so differences are weight effects only; per layer expert-share TV against the student.

## Prediction
[host, mine] The fine-tunes (300 iterations at 0.25x learning rate) change the FFN banks diffusely and slightly: per
layer routing TV vs the student stays below 0.05, and the three most-changed layer/expert units hold less than 40% of the
total squared FFN weight change (uniform would be 12.5% for 3 of 24).

## Kill criterion
Falsified if any checkpoint has a layer with routing TV >= 0.05, or the top-3 units hold >= 40% of the squared FFN
weight change (concentrated change). Each condition is reported separately.

## Baseline
The shipped student on identical sequences. Accuracy of these checkpoints is quoted from E040a/E040b summaries, not
re-measured here.

## Split and decode mode
133 selection rows, teacher-forced on the shipped student's shipped-mode greedy sequences (left-truncated to 128). No generation by the
compared checkpoints.

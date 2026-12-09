# E036 hypothesis: arithmetic and unit-conversion pivot [host]

Written before any run on the 2,657-row active training file and the 150-row held-out arithmetic eval.

Prediction (the falsification number is in brackets):
- The distilled student (`build/S3-T19b/student_best.pt`) reaches at least 90% valid `<calc>` syntax on the
  arithmetic eval, measured on the expression the model writes before runtime injection. [falsified if < 90%]
- The student reaches at least 80% calc answer accuracy (the expression evaluates to the gold result). [falsified if < 80%]
- Teacher and student both keep the old 45-token eval loss within 10% of the values in build/S3-T18 and build/S3-T19.
  [falsified if worse by more than 10%]

Stop rule (from the owner brief): if student calc validity stays below 50% after the first full run, stop and
report instead of tuning.

Labels: every result is `[host]`. Nothing here is a calculator claim.

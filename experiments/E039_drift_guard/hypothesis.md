# E039 drift guard hypothesis

Label: [mine].

## Planned change

Add a read-only monitor that scores the E039 constrained shipped configuration and its incumbent against the fixed no-regression limits: 45-token loss <= 3.858, story loss <= 4.239, and arithmetic syntax rate >= 98%. The E039 change is decode-only, so checkpoint losses are expected to be identical; syntax is measured separately in each shipped decode mode on the authorized arithmetic eval.

## Prediction

[mine] Both configurations retain the same teacher-forced losses because they use the same checkpoint. The constrained configuration's arithmetic syntax rate is expected to be at least 98%.

## Kill criterion

Reject E039 if any candidate metric fails its limit or if the pre-existing overfit monitor trips. Missing or invalid metrics are not passes and cannot support keeping E039.

## Baseline

Incumbent is the unmodified S3-T19b student in shipped runtime-injection mode. Candidate is the same checkpoint with the E039 plan constant set and constrained shipped decoding. No weights are modified.

## Split and decode mode

45-token loss uses the existing general, name-recall, and calc 45-token eval files. Story loss uses the existing frozen story validation tokens. Syntax uses the existing arithmetic eval under incumbent shipped runtime injection and candidate constrained shipped runtime injection. The 150-row eval is used only for this final O46-passing candidate; F51 probe data is not accessed by this guard.

## Reproducibility

The guard command and all data/checkpoint paths will be recorded in the verdict. All measured values are labelled [host].

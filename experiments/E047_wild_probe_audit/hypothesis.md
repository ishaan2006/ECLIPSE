DRAFT

# E047: wild-probe audit of the final candidate

## Hypothesis and provenance

[mine] A final candidate that improved repeatedly used selection rows without overfitting should preserve the v2 student's performance on the held-out E039a probe split in shipped mode.

## Prediction

[mine] No class drops more than 2 points relative to v2 on the probe split. Report results per failure class and per digit length.

## Protocol

[mine] Run the final candidate and v2 student on the E039a probe split in shipped mode. The probe split is for monitors and this final audit only; it is read-only for selection and must not select or tune the candidate. The 150-row eval remains reserved for a final candidate winner.

## Kill criterion

[mine] Reject the candidate if any class drops 2 or more points below v2 on the probe split.

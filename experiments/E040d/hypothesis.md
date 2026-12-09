DRAFT

# E040d Muon / M3 optimizer swap — [paper]

## Prediction

Replacing the current optimizer with Muon and then M3 as separate arms, applied to 2D weights only, will be neutral under the common E040 schedule. The frozen power-of-two shifts and INT8 clamp may interact poorly with orthogonalized updates `[mine]`.

## Kill criterion

Kill on any clamp or no-regression loss-limit breach, as specified in section 7 of `docs/STAGE3_UNIFIED_PLAN.md`.

## Verification and limits

Run only if E040a–E040c leave budget. No run has been performed; this file is a draft.

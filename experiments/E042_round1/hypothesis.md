DRAFT

# E042 verified dreaming, round 1 — [v2] + [paper]

## Prediction

Round 1 of verified dreaming with neighborhood variants, random-expert samples for half the student samples, MASS-lite gradient alignment, evaluator-verified answers, a short-fine-tune selection trial, soft decay, and at least 70% replay will improve reverse-conversion direction buckets. Over two rounds this curriculum is predicted to fix most reverse-conversion direction errors while precedence remains residual `[v2]`.

## Kill criterion

Kill if no bucket improves after a round, as specified in section 7 of `docs/STAGE3_UNIFIED_PLAN.md`.

## Verification and limits

This draft covers round 1 only. Keep dreams only when evaluator-verified and the trial improves held-out selection loss. No run has been performed; this file is a draft.

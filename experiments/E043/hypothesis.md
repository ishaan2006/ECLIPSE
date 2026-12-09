DRAFT

# E043 trunk-branch mixture and soup — [v2] + [paper]

## Prediction

Branch recipes from the incumbent, including the frequency-tier arm with early layers at 0.5x and late layers at 1.0x `[paper, adapted by mine]`, will produce a small gain from checkpoint soup. Archive all recipes and scores, apply novelty pressure, then fit the planned quadratic mixture over the archive.

## Kill criterion

Kill if the replicate noise floor is larger than the gain, as specified in section 7 of `docs/STAGE3_UNIFIED_PLAN.md`.

## Verification and limits

Evaluate branches on the fixed 133-row selection split, with replicate noise measured before accepting a gain. No run has been performed; this file is a draft.

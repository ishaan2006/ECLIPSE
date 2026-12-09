# F84 dream round ledger hypothesis

Hypothesis [mine]: each append-only record will reconcile candidate and accepted row counts, preserve incumbent/training/gate metadata, report replay by row occurrence and token fraction when token counts exist, and reject a round that violates the 70% replay quota.

Falsifier: counts do not reconcile, metadata is lost, token fractions are computed from incomplete token counts, duplicate round IDs overwrite, or a quota violation is recorded as accepted.

Acceptance uses synthetic ledger rows only; no selection/probe/final-eval records are read.

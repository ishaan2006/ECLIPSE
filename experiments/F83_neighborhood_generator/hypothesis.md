# F83 neighborhood generator hypothesis

Hypothesis [mine]: evaluator-verified digit, length, commutative-swap, and phrasing variants preserve their declared transformations, including the original digit width when a source contains leading zeroes.

Falsifier: an accepted variant has an invalid answer, changes an undeclared operand/order property, or a same-length transformation changes digit width; invalid and overflowing candidates must be rejected with lineage.

Acceptance fixtures are synthetic. The generator is not run on probe or final-eval rows.

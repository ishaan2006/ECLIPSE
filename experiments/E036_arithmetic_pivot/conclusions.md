# E036 conclusions [host]

1. **Validity was learned; correctness was not, for the student.** The student writes a well-formed `<calc>` span 98.7% of the time, and ends its reply 100% of the time on the held-out eval. Its answer accuracy is 59.3%, short of the 80% target. The hypothesis is falsified on accuracy, and met on syntax.
2. **The gap is copying and operation choice, not grammar.** Of 61 wrong student replies, most are digit-level copy errors on the operands (`351+905` -> `351+90`, `263+975` -> `263+955`, `8668*3221` -> `8688*312`). Others pick the wrong operation (`828/36` -> `82*36`, `(57-15)*15` -> `(57+15)/15`).
3. **Overflow (`ERR`) is not learned.** On the "calc errors" category the student writes a plausible small expression instead of an overflowing one, so it reaches 0.533 on a category where the correct output is `ERR`.
4. **Teacher-to-student loss does not carry over.** The teacher reaches 98% answer accuracy, but the student only reaches 59%. The student's arithmetic bot-token loss (0.21) is far above the teacher's (0.12), and distillation did not transfer the teacher's exact digits within 1,500 iterations.
5. **Units are the easiest category.** Unit conversions are 100%, and word problems 90%, probably because their operands are shorter and more regular.
6. **General chat regressed.** The old 45-token eval loss rose from 1.59 (warm start) to 3.78 for the student and from 1.24 to 5.59 for the teacher. This is the expected cost of an arithmetic-heavy training set, and it has to be reported, not hidden.
7. **Checkpoint selection mattered.** Selecting on the general eval chose the untrained student (run1). Selecting on held-out training expression accuracy (v2) produced a usable student, and this is the reason v2 is the reported run.

## Next steps (not run)
- Operand copying is the main error. A targeted experiment would test whether longer training or a loss weight on expression tokens fixes the copy errors.
- `ERR` needs explicit training examples with overflowing operands, or the overflow check has to live in the runtime.
- Phase 3 weight edits and the sign-regime and direction experiments from the two papers are untested for this checkpoint.

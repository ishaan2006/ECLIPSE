# FFN Observatory blockers

Only real blockers are listed. Implementable work continues without them.

## B001 Research-grade inputs are not yet selected (affects research features, not the tool)
- Resolved for the tool: the trained checkpoint `build/S3-T19b/student_best.pt` and training-corpus rows were used as
  explicit inputs for the collect, verify, validate, inspect, and export workflow (VALIDATION.md).
- Still open: no evaluation split or probe split is consumed or registered. Research experiments need the owner to
  name the checkpoint, the selection rows, and the split files (with hashes) that a committed hypothesis will use.
  Smallest action: a `hypothesis.md` plus the split manifest path. Nothing here blocks the tool itself.

## B002 Protected evaluation splits and probe access are not built (affects R47, R51, R52, R118, and every final-eval feature)
- Exact blocker: the split registry, evaluation broker and probe roles are design-only. Protected data must not be
  touched to test integration (spec section 7).
- Not an external blocker: building them with synthetic fixtures is independent work that has not started. Real
  registration of a split needs owner-supplied split files and hashes.

## B003 Stage 2 and integer adapters are not implemented (affects F05, R41, R42, R43, R61, R113)
- Exact blocker: no Stage 2 integer-observation adapter exists, and the Stage 3 model has no end-to-end integer
  inference path. The spec forbids inferring integer support from primitive operators.
- Remedy: write the adapter against `reference/stage2_ternary_llama_reference.py` and `reference/stage3_integer_ops.py`
  with golden-case tests. Record Stage 3's ReLU and quantization-order differences as semantic mismatches (R41).

## B004 Emulator and device evidence are unavailable to this feature set (affects R111, R113, R114, R115)
- Exact blocker: no CEmu full-model harness is wired to this workbench. The stand-in ROM is labelled
  `[CEmu-standin-rom]` and is not device evidence. No physical device is involved.
- Remedy: none needed for host work. Those features stay not_started until the harness exists.

## B005 Browser validation depends on the unbuilt viewer (affects F08, F09, F10, F11)
- Not an external blocker: the API and viewer are independent work that has not started.

## B006 Overhead above the spec target (performance, not correctness)
- Measured: 46.7% on CPU and 92.5% on MPS for the trained model (target: under 20%, an initial goal).
- Not a blocker for correctness. The optional follow-up is an on-device reducer with equivalence tests against the
  NumPy reducer. Not done.

## B007 Cross-device counts differ by design of float32 (documentation, not a defect)
- 162 of 6,144 neurons differ between CPU and MPS on the trained model (0.008% of activations).
- Counts are exact within a device. A cross-device comparison must be labelled as a measurement.

## Session-limit pause (RESOLVED 2026-11-12, swarm leader)
- Claude hit an account-wide 5-hour session limit on earlier workers A1-A6.
- Resolved via D030: tasks were transitioned to `--agent codex` (gpt-6-luna) and resumed in parallel across all 6 audit worktrees. No live blockers on dispatch.

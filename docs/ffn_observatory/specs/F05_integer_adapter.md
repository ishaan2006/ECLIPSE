# F05: Stage 3 integer observation adapter

The `stage3-integer` adapter describes the observable routed FFN banks and
integer stage representations in `reference/stage3_integer_student_reference.py`.
Topology is supplied as explicit layer, expert, and hidden-channel dimensions;
the adapter does not claim inference support just because primitive integer
operators exist.

`stage_descriptors()` records the hidden path in reference order: signed
projection accumulator, positive square, uint8 code quantized at scale 1/64,
actual stable top-k selection, masked code, and exact down-projection input.
This ordering is a semantic mismatch with the QAT float sequence path where it
differs. The standalone `relu_squared_expert` primitive's signed-square behavior
is also documented as a mismatch; no model semantics are silently changed.

Only routed banks are supported. Anchors, recurrence, attention, logits,
per-position execution taps, and parity claims are explicit unsupported
capabilities. Observed integer results carry `[host-int]`. Stage traces can be
passed to the shared pipeline inspector, which returns unavailable entries for
stages not captured. A normal `ObservationSession` and `RunStore` persist
aggregates with the existing exact-count path.

Run the synthetic fixture tests with:

```sh
.venv/bin/pytest -q tests/test_ffn_observatory_integer_adapter.py
```

The fixture's durable counts are synthetic `[host-int]` observations, not a
real-checkpoint execution result.

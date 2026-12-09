# X31 to X48 triage

Label: [host]. Triage only; no numbers here. Written before any run.
Basis: tools/ffn_observatory/adapters/stage3_sequence.py (not supported: per-position trace capture, attention heads,
integer inference, cached generation), tools/ffn_observatory/aggregate.py (per-neuron totals; optional per-neuron
histograms), train/stage3_model.py (hidden codes are not stored per token), existing hook-based interventions.py.

Definition: RUNNABLE_NOW means answerable with existing code plus a direct (teacher-forced) forward pass or existing
intervention hooks, with no new per-token FFN trace capture and no attention-head capture. Experiment-local scripts
under experiments/X<NN>/ are used; no new module under tools/ is added by this triage.

| ID | Status | Exact missing capability (if blocked) |
| --- | --- | --- |
| X31 | BLOCKED | Per-token, per-layer FFN hidden codes joined to row ids (adapter keeps only per-neuron totals across tokens). |
| X32 | BLOCKED | Per-token, per-layer FFN codes (a neighborhood metric on codes needs them per token). |
| X33 | BLOCKED | Per-token joint codes to count distinct code vectors; aggregate histograms give only per-neuron marginals and are optional in BankAccumulator, so distinct codes and code entropy cannot be recovered. |
| X34 | BLOCKED | Per-token codes with position labels. |
| X35 | BLOCKED | Per-token codes with prompt/reply position labels. |
| X36 | BLOCKED | Per-token expert routes. Per-row route counts are not stored (record_routing is aggregated across tokens), so failing and passing rows cannot be separated. |
| X37 | BLOCKED | Per-token router logits (observer receives argmax indices only). |
| X38 | BLOCKED | Per-token pre-clamp codes ("pre_clamp_codes" stage exists but is only aggregated, not stored per token). |
| X39 | BLOCKED | Per-token near-miss ranks of the top-k selection (selection mask only aggregated). |
| X40 | BLOCKED | Per-token, per-layer trace joined to rows (settle depth needs per-layer logit lens per token; component capture exists but stores no joined per-row frames). |
| X41 | BLOCKED | Attention-head capture (not supported). |
| X42 | BLOCKED | Attention-head capture plus per-token FFN codes. |
| X43 | RUNNABLE_NOW (not run) | None blocking: component_capture residual sites plus research/linear_probe.py exist. Not run in this pass; needs a label definition (digit token at which position) from the owner. |
| X44 | RUNNABLE_NOW | None: zero_neuron intervention hooks plus a logit read on a teacher-forced pass. |
| X45 | RUNNABLE_NOW (not run) | None blocking (autograd on a hook at the down-projection input, ablation via interventions). Not run in this pass; larger script. |
| X46 | RUNNABLE_NOW | None: direct teacher-forced forward pass on gold replies. |
| X47 | BLOCKED | Depends on X31 to X43 outputs that are themselves blocked. |
| X48 | BLOCKED | Definitions and code of experiments 1 to 5 are not in this checkout (no X01 to X05 folders; only build/x01/o1_stamp.json). Other checkpoints (S3-T17, S3-T18, S3-T19) carry no stamp or 133-row baseline records; only S3-T19b has O1_selection_baseline. |

Scope note: per-token capture (adapter, runner frames, storage, server, observe_prompt) is separate owner-scoped work.

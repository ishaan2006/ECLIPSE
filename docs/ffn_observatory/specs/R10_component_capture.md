# R10 direct logit attribution and the shared component capture layer [host]

Status: implemented with synthetic and random-init tests. No checkpoint, calculator, or protected split was used.
Labels: every number here is `[host]` (float32 PyTorch on the Mac). Nothing here is `[device]`.

Implementation:
- `tools/ffn_observatory/research/component_capture.py`: shared capture layer (sites, registry, capture context, trace, budgets).
- `tools/ffn_observatory/research/logit_attribution.py`: fixed-normaliser decomposition, margins, tolerance checks.
- Tests: `tests/test_ffn_research_component_capture.py` (14 tests), `tests/test_ffn_research_logit_attribution.py` (14 tests).

Spec references: `docs/architecture/FFN_OBSERVATORY.md` section 14 (R10), section 15 (shared capture), section 18 (state model).

## 1. Shared capture API (used by R11, R12, R13, R15-R17, R19-R21, R23)

Do not write a second tracing framework. Every residual-component capture goes through this module.

| Name | Meaning |
|---|---|
| `ComponentSite(site_id, kind, layer_index, module, capture_mode)` | One residual increment. `capture_mode` is `module_output` (embedding, layer embedding) or `residual_delta` (a residual block; the increment is `output - input`). |
| `HeadPlan(final_norm, class_head, token_head, dense_head, copy_gate, copy_operator_scalar)` | Modules needed for exact logit decomposition. |
| `ComponentRegistry(architecture_id, sites, unsupported_sites, head)` | The sites one architecture really exposes, plus explicit reasons for every unsupported or absent site. `require(site_id)` is the only lookup. |
| `build_stage3_component_registry(model)` | Declares the Stage 3 sites. Any other model type raises `UnsupportedArchitectureError`. |
| `component_capture(model, registry, *, site_ids=None, byte_budget=..., verify_model_state=True)` | Context manager. Yields a `ComponentTrace`. Run the forward pass inside the block. |
| `run_with_component_capture(model, registry, token_ids, *, site_ids=None, byte_budget=...)` | Convenience: one forward pass, returns `(logits, trace)`. |
| `ComponentTrace` | `increments[site_id]`, `final_residual` (pre-norm), `final_norm_output`, `bytes_captured`, `closed`. `require(site_id)` raises `ComponentNotCapturedError` for a site that was not requested. |

Declared Stage 3 sites (`[host]`, tiny config with layer types mingru/attn/mingru gives 7 increment sites):
- `embedding`: output of the token embedding table.
- `layer:<i>/layer_embedding`: only when `per_layer_embeddings` is on.
- `layer:<i>/mixer`: the sequence mixer's residual increment. For minGRU this is the stacked recurrent state; for attention it is `o_proj(attention)`.
- `layer:<i>/ffn`: the routed expert MLP's residual increment, including the anchor bank when present.
- The final RMSNorm input and output are always captured with every context (the decomposition needs them).

Declared unsupported sites (fail closed with `UnsupportedComponentSiteError`):
- `layer:<i>/attention_head`: Stage 3 attention is one causal window with a single `kv_dim` projection and no head split. No per-head site exists; no fake heads are created.
- `layer:<i>/attention_weights`: O(T^2) matrices are not captured by this layer. A later budgeted attention feature owns that.
- `layer:<i>/recurrent_state_per_timestep` (minGRU layers): the increment is the only residual site.
- `copy_operator`: a logit-level term. It is absent when `use_copy_operator` is false, and otherwise read through logit attribution, not as a residual site.
- `head/class`, `head/token` (dense-head models) and `head/dense` (class-factored models).

Unknown site names also raise `UnsupportedComponentSiteError`, and the message lists the supported sites.

### Capture rules
- Eval mode and `torch.no_grad()` are forced for the duration of the context. Training flags are restored on exit.
- Hooks are removed on every exit path, including exceptions and budget failures. Test: `test_hooks_are_removed_and_rng_restored_after_budget_failure`.
- RNG state (CPU, and CUDA when available) is restored on every exit. MPS generator state is not saved by this layer. Capture performs no random draws, which the tests check on CPU only.
- Model parameters and buffers are hashed before and after (local `_state_digest`, same contract as `interventions.model_state_digest`). A change raises `ComponentCaptureError`.
- Nested contexts on the same model are refused. A site firing twice inside one context (for example two forward calls) is refused. Open one context per forward pass.
- Byte budgets: each tensor is charged before it is stored (`numel * element_size`). Exceeding the budget raises `TraceBudgetExceededError` and stores nothing from that tensor. The default budget is 64 MiB.
- Site requests are validated before any forward pass runs, so a refused request changes no state.

### Known issue outside this module
`tools/ffn_observatory/interventions.py::model_state_digest` raises `RuntimeError` on 0-dim buffers, such as the `frozen_shift` scalar in `PowerOfTwoInt8Linear` (every Stage 3 layer). This module therefore uses its own `_state_digest`. The owner of `interventions.py` should fix the original helper (`reshape(-1)` before `view(torch.uint8)`) and then this module can import it again.

## 2. Logit decomposition (R10)

For one forward pass, with the query `(position p, target token v)`:

1. The final residual `r` is the sum of the captured increments `c_i` (all registry sites; a partial trace is refused). Residual identity error is reported.
2. Fixed normaliser: `s_p = 1 / sqrt(mean(r_p^2) + eps)`, computed from the actual residual at this pass. The norm's `eps` is used (`torch.finfo` epsilon if `None`).
3. Normalised component `u_i = c_i * s_p * g` (`g` is the RMSNorm weight). `sum_i u_i` equals the captured normalised state. The identity error is reported.
4. Heads are affine in the normalised state with the effective weight the forward pass uses (dequantised `codes / 2^shift` for QAT power-of-two layers, raw weight otherwise).
5. Class-factored head (`v = 32c + t`): `component_i = W_class[c] . u_i + W_token[v] . u_i`. The class part and the token part are reported separately. Same-class margins cancel the class part exactly (`attribute_margin`).
6. Dense head: `component_i = W[v] . u_i`. `class_part` is `null` with status `not_class_factored`, never a fabricated zero.
7. Bias: summed from the head modules that have a bias. When no head has a bias, `bias` is `null` with status `absent_by_architecture`. A real zero bias is `0.0` with status `present`.
8. Copy boost: `sigmoid(copy_gate(h_norm)) * copy_operator_scalar * presence`, where presence is 1 when `v` appears at or before position `p`. Reported as its own term. When the model has no copy operator it is `null` with status `absent_by_architecture`.
9. `remainder = observed_logit - (components + bias + copy boost)`. It is reported explicitly and never distributed among components.
10. `assert_reconstruction_within_tolerance(report)` raises `ReconstructionToleranceError` when any row's `|remainder|` exceeds the declared tolerance `RECONSTRUCTION_ABSOLUTE_TOLERANCE = 1e-4` (logit units, float32 forward pass, float64 bookkeeping).

Quantisation: fake-quant rounding happens inside each increment, and the head uses the same dequantised weights in the forward pass and in the decomposition. No separate quantisation term exists at this site, and the report states that (`quantisation_status`) instead of inventing one.

Normaliser nonlinearity: `s_p` is fixed from the actual residual, so the decomposition is exactly linear in the components at this pass. Changing one component would change `s_p`; that is a causal question and belongs to an intervention, not to this attribution.

This describes attribution at this forward pass. It is not a causal effect. Use `tools/ffn_observatory/interventions.py` for causal claims.

### Measured [host] results
- Analytic toy (hand-chosen weights, `test_toy_components_and_bias_reconstruct_logits_exactly_with_analytic_terms`): component terms match the analytic values and bias is explicit; reconstruction error below 1e-5.
- Tiny Stage 3-shaped model (width 32, class-factored head, copy operator, QAT): max remainder below 1e-4, asserted by tests.
- Stage 3 config `train/configs/stage3_final.json` shape (width 256, 6 layers, 13 sites), random init seed 0, 18 queries, T=16: max `|remainder|` 1.44e-6, normaliser identity error 3.5e-7, residual identity error 3.9e-7, 0.03 s wall time. Random weights only; no trained checkpoint was loaded.

## 3. Adversarial and null-vs-zero coverage (tests)
- Wrong final-norm gain in the decomposition (correct capture): remainder above 0.1, tolerance check raises.
- Wrong copy scalar in the head plan: remainder above 0.1, tolerance check raises.
- Partial trace (one site only): refused with `partial trace`.
- Out-of-range position or target: refused. Batch size other than 1: refused.
- Zeroed FFN increment: captured as `0.0` (present). Non-requested site: `ComponentNotCapturedError`, never zero.
- Zero head bias: `0.0` with status `present`. Absent bias: `null` with `absent_by_architecture`.
- Copy boost for an unseen token: `0.0` with status `present`. Absent copy operator: `null`.
- Dense head: class parts `null`, never zero.

## 4. Limitations
- Batch size 1 only. The decomposition refuses other batch sizes rather than silently using row 0.
- Float32 forward passes only; quantised integer inference is not covered (R41-R45 territory).
- Attention heads and attention weights are not captured (declared unsupported).
- The class-factored decomposition depends on the head layout `v = 32c + t`. Other head layouts need a new `HeadPlan` entry.
- Capture is not a causal intervention. Reports say so.
- MPS RNG state is not saved; the RNG claim is verified on CPU only.
- The shared digest helper here duplicates `interventions.model_state_digest` because of the 0-dim buffer bug above. Remove the duplicate once that helper is fixed (per the DRY rule, after the second duplication is resolved in one commit).

## 5. State model (spec section 18)
Existing states used: `Model` (ready-eval; dirty and released on exit; restoration verified), `Trace coverage` (complete; `subset-of-channels` is refused for decomposition), `Numeric value` (finite-zero versus unavailable, kept distinct), `Intervention` (not used; capture is not an intervention).

New states and transitions introduced: see `agent_state/ffn_observatory/state_transitions.json` entries in the R10 report (`component_capture_context`, `component_trace`, `attribution_row`). The tests named in the report exercise each transition.

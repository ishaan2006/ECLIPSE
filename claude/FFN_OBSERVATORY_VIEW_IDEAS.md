# FFN Observatory: redesign plan for Explore and beyond

Written 2026-11-13, extended the same night. Status: plan only, nothing built.
Scope: the Explore page (`tools/ffn_observatory/viewer/viewer.js`), its data capture, and three new pages
(Neuron, Workbench, Atlas).

Labels used in this file:
- **Verified**: read from the code or measured on a real run during this session.
- **Hypothesis**: a guess that still needs a test.
- **Estimate**: a number I reasoned out and did not measure.
- Where an existing module is cited as a building block, only its header was read. It was not run.

Contents:
1. Verified facts about the current observatory
2. The plan: one selection, many lenses
3. Data to collect and calculate (84 items)
4. Capture tiers
5. Look and feel fixes for the two current graphs
6. Build order and what would change it
7. Left out on purpose
8. Appendices: every earlier idea set from this session
9. Addendum (2026-11-14): independent 3D scenes and 2D lenses, suggested pairings, items 85 to 110.
   Section 9 supersedes the "2D│3D" toggle in 2.1 and the "3D mode" column in 2.3.
10. Revised concept (2026-11-14): questions first, automatic diagnosis, codebook, failure inbox, agent outputs,
    claim ledger, the nine core views, items 121 to 125. Section 10 supersedes the build order in section 6.

Companion file: `FFN_OBSERVATORY_GRAPH_CATALOG.md` is the full list of every 3D scene and 2D lens (S1 to S20,
L1 to L34, C1 to C20), the research behind them, experiments X1 to X7 and data items 111 to 120. Where this file
and the catalog both list views, the catalog is the complete one. The data list runs 1 to 84 (section 3), 85 to
110 (section 9.6), 111 to 120 (catalog) and 121 to 125 (section 10.8).

---

## 1. Verified facts about the current observatory

### 1.1 The model as the observatory sees it

- 6 layers x 4 routed experts x 256 neurons = 24 banks, 6,144 neurons. Top-1 routing: each token goes to one
  expert per layer.
- FFN activation (`train/stage3_model.py`, `_apply_relu2_and_topk`): `relu(h)` squared, then top-k with k = 32,
  then with QAT on, `round(act * 64)` clamped to 0..255 and divided by 64.
- So each token activates exactly 32 of 256 neurons per layer, and 6 x 32 = 192 neurons in the whole model.
  Measured on `custom-prompt-run-20261113-210954`: every bank's summed activation count equals
  `bank_opportunities x 32` (for example `layer:0/routed:3`: 8 opportunities, 256 activations).
- The clamp ceiling is 255 / 64 = 3.984375. In that run, 1,964 of the 1,995 firing neurons have maximum exactly
  3.984375, and 1,939 of 1,995 were saturated every time they fired.
- Consequence: after the clamp, a layer's output is close to a binary code. What carries information is *which*
  32 neurons fire, much more than how hard. Real magnitudes exist only before the clamp (stage `pre_clamp_codes`,
  which the adapter can capture).
- Caveat: this is one prompt of 17 tokens. Treat it as a strong hint until it is checked on the 133 selection rows.

### 1.2 What the Explore page does today

- Shows one bank at a time, chosen from a dropdown.
- `renderBars` places neuron i at `(i % 16, i / 16)`. Neighboring cells are unrelated, so position means nothing.
- 3D height and color encode the same metric, so 3D adds nothing over the 2D heatmap.
- The 2D heatmap wraps at however many 24 px cells fit (about 43 per row), so the same neuron sits at different
  places in 2D and 3D, and selecting a neuron does not highlight it in the other view.
- A 256-cell grid is 87% empty by construction for a single token (32 of 256), and about two-thirds empty for the
  whole 17-token run (1,995 of 6,144 fire at all).
- The 3D floor is `GridHelper(20, 20)` under a 16 x 16 bank, and tall bars clip at the frame.

### 1.3 Token Playback shows placeholder data

- `collect` never writes per-token frames. The run manifest has `trace_policy: "off"` and `trace_shards` is empty.
- When a run has no `playback_data.json`, `_get_playback_recorder` in `server/app.py` builds a fake sample:
  tokens `[1, 2, 3, 4, 5]` and 8 values of `0.1 * (pos + 1)` per bank. That is the "Input token: 1, Predicted
  next: 2, Expert: n/a, 0 / 4" seen in the GUI.
- `renderPlaybackFrame` only writes text. It never redraws the graphs.
- Correction: an earlier draft of this file said per-token data was already recorded. It is not. Real per-token
  capture is Phase 0 of the plan.

### 1.4 Building blocks that already exist

`playback.py` (frame format and reader), `coactivation.py`, `ablation.py`, `interventions.py`, `compare.py`,
`identity.py`, `aggregate.py`, and under `research/`: `logit_lens.py`, `logit_attribution.py`,
`activation_patching.py`, `component_capture.py`, `attention_view.py`, `copy_alignment.py`,
`pointer_hit_curves.py`, `minimal_pairs.py`, `steering_sweep.py`, `router_on_errors.py`, `findings.py`,
`row_history.py`, `latency_model.py`, `notebook_export.py`. The tokenizer is loaded in `tools/observe_prompt.py`
(`datasets/stage3_tok_v1/tok_v1.model`). The integer path has its own adapter (`adapters/stage3_integer.py`).

---

## 2. The plan: one selection, many lenses

### 2.1 Concept

Explore gets one shared **selection**: run, token position, layer and expert, neuron, and an optional comparison
target. A **view picker** swaps the graph. A **settings drawer** controls what the graph encodes. Every view reads
the same selection, so a click in one view updates all the others. The question the page answers changes from
"how many times did each neuron fire" to "why did the model output this token, and which parts did it".

```
┌ TOKEN STRIP: what is 13 plus 29 │ <calc> 1 3 + 2 [0] </calc>   ✗ gold 9 ┐
├ FINDINGS: L3 flips "9"→"0" · #54 pushes "*" · 31 of 32 at clamp ─────────┤
├ VIEW [Route map ▾]  2D│3D   Compare [none ▾]   ⚙ Settings   🔗 Copy link ┤
│                                             │ INSPECTOR                  │
│              main graph                     │ L3 E0 #135                 │
│                                             │ writes "+", fired on 1 3 + │
│                                             │ [Open neuron] [Intervene]  │
├ SECOND VIEW (optional, pinned): any other lens, same selection ──────────┤
└ Neuron table (collapsed, kept for accessibility) ────────────────────────┘
```

How a session would go (worked example, invented values):
1. Type "what is 13 plus 29" in Prompt Lab. The reply is `<calc>13+20</calc>`. The last digit is wrong.
2. Open Explore. The token strip shows the reply with the wrong digit marked. Click it.
3. Route map shows which expert each layer picked for that token and how confident the router was.
4. Layer lens shows the prediction was "9" up to layer 2 and became "0" at layer 3.
5. Push and pull, on layer 3, shows the handful of neurons that pushed "0" over "9".
6. Click one. The Neuron page shows what it writes, when it fires and how often it is clamped.
7. Send it to the Workbench, ablate it with a random-neuron control, then run the 133-row gate.

### 2.2 Phase 0: capture real data

Everything else depends on this.

- Per-token frames: for each token and layer, the chosen expert, the 32 selected indices, their codes and their
  pre-clamp codes. Estimate: about 192 entries per token, so the 133 selection rows stay small.
- Router logits per layer (gives the routing margin).
- Decoded token text, plus the generated reply appended to the observed sequence
  (`FFN_OBSERVATORY_IMPROVEMENTS.md` 1.1).
- Logit lens and direct logit attribution computed at collect time.
- Write labels: for each neuron, the tokens its output weights promote. Computed once per checkpoint from weights.
- Remove the placeholder sample. A run without frames shows "not captured", in line with the viewer rule that null
  is never shown as 0.

### 2.3 Phase 1: the views in the picker

| View | Question it answers | 3D mode |
|---|---|---|
| Route map (default) | Which expert did each layer pick for this token, and how sure was the router? | Six stacked slabs, route drawn as a line, the 192 active neurons lit |
| Active set | Which 192 neurons fired, what do they write, did they help? | No |
| Cut line | What did top-32 drop and what did the clamp flatten? | No |
| Token timeline | When does each neuron fire across the prompt and the reply? | No |
| Layer lens | At which layer does the prediction turn right or wrong? | Margin ribbons through the layers |
| Push and pull | Which neurons pushed gold, which pushed the wrong token? | Bars above and below the floor |
| Translator | Fired on which prompt tokens, writes which output tokens? | No |
| Code overlap | Which tokens does this layer treat as the same? | No |
| Bank grid | Where is a specific neuron? (today's view, fixed 16 x 16, linked) | Today's bars |

3D is kept only where depth or sign carries information.

**Route map**
```
        E0     E1     E2     E3
L5    [ .  ] [ ██ ] [ .  ] [ .  ]
L4    [ ██ ] [ .  ] [ .  ] [ .  ]     line = route of the selected token
L3    [ .  ] [ ██ ] [ .  ] [ .  ]     tile shade = router margin
L0    [ .  ] [ .  ] [ .  ] [ ██ ]     click a tile to open that bank
```

**Active set**: only the neurons that fired for the selected token, grouped by layer, each drawn as a chip with
its write label, its signed push and a clamp marker. 192 chips fit on one screen.

**Cut line** (specific to this architecture)
```
code                                    pre-clamp values, sorted by rank
900 █
600 █ █                 clamp 255 ─────────────── everything above is flattened
255 █ █ █ █ █ █ █ ░ ░ ░ ░
  0 ───────────────┼──────── rank
              top-32 cut: ranks 33 to 40 are near misses
```
Shows how much information the clamp and the top-k cut throw away per token. Feeds F80 (INT8 clamp tracker) and
the E044 gate.

**Token timeline**
```
            what  is   13  plus  29  <calc> 1   3   +   2   9  </calc>
L0 E2 #41   ░░░   ░░░  ███  ░░░  ███  ░░░   ██  ██  ░░  ██  ██  ░░░
L3 E1 #166  ░░░   ░░░  ░░░  ░░░  ░░░  ███   ░░  ░░  ░░  ░░  ░░  ███
rows = neurons, sorted by the first token where they fire
```

**Layer lens**
```
          pos7  pos8  pos9  pos10
L5        "3"   "+"   "2"   "0"
L3        "3"   "+"   "2"   "0"  <- flips here
L2        "3"   "+"   "2"   "9"
cell color = gold-token margin
```
Lens values are diagnostic projections of intermediate states, not model predictions.

**Push and pull**: per neuron, code x (output weight direction . (gold minus predicted)). Bars above the floor
help gold, bars below push the wrong token. Direct logit attribution describes one forward pass. It finds
suspects and is not a causal claim. The Workbench is what confirms them.

**Translator**
```
 fired on (prompt tokens)      neurons              pushes up (output tokens)
   "1"  ━━━━━━━━━━┓           ┏━ #41 #77 #203 ━━━━━━ "1"
   "3"  ━━━━━━━━━━╋━━━━━━━━━━━╋━ #135 #12 ━━━━━━━━━━ "+"
   "plus" ━━━━━━━━┛           ┗━ #166 ━━━━━━━━━━━━━━ "</calc>"
```
A copy neuron is a straight band ("3" in, "3" out). A crossed band is a candidate bug.

**Code overlap**
```
Layer 3 codes        "5"    "0"    "9"    "+"
"5"                  1.00   0.81   0.34   0.03
"0"                  0.81   1.00   0.31   0.06
```
Jaccard overlap between the 32-neuron sets of two tokens (numbers above are invented). Hypothesis: if two digits
share most of their code at a layer, later layers cannot tell them apart, which would explain class A digit-copy
errors. Cheap to test once frames exist.

### 2.4 Phase 2: settings drawer and sharable state

- Encodings: choose what color, height and size show (count, rate, pre-clamp magnitude, signed push, headroom,
  difference from the comparison target).
- Layout: index order, sorted by value, or grouped by write label.
- Filters and scale: hide silent neurons, top-N only, linear, log or stepped.
- Compare: another run, another token or another checkpoint. Every view then shows the difference
  (`FFN_OBSERVATORY_IMPROVEMENTS.md` 1.2).
- Presets and links: the whole state goes into the URL hash through `router.js`, so a finding can be pasted into
  `hypothesis.md` as a link.

### 2.5 Phase 3: Neuron page (`#/neuron/L3/E0/135`)

One page per neuron: write labels, the tokens it fired on, top contexts, pre-clamp histogram, share of firings at
the clamp, co-firing neurons, competition pairs, and history across checkpoints. Every view links here.

### 2.6 Phase 4: Workbench page (causal tests)

```
┌ A: "what is 13 plus 29" ──────┐ ┌ B: "what is 13 times 29" ─────┐
│ <calc>13+29</calc>            │ │ <calc>13*29</calc>            │
└───────────────────────────────┘ └───────────────────────────────┘
┌ INTERVENTIONS ──────────────────┐ ┌ RESULT ──────────────────────┐
│ L3 E0 #54   ablate   [on]       │ │ output: 13+29 → 13*29        │
│ L3 E0 #135  clamp 2.0 ──●──     │ │ P("+") 0.91 → 0.34           │
│ patch L3 E0 from B   [on]       │ │ control (random 2): no flip  │
│ [Run on 133 selection rows]     │ │ gate: b, c, sign-test p      │
└─────────────────────────────────┘ └──────────────────────────────┘
[Save as experiment]
```
- Ablate, clamp or scale from an intervention list (`FFN_OBSERVATORY_IMPROVEMENTS.md` 2.1), with draggable 3D bars
  in Push and pull ("mixing desk").
- Patch activations from a minimal-pair prompt.
- A random-neuron control runs by default. Then the 133-row paired gate runs as a background job.
- Save the result as an experiment, with an intervention ledger so nothing is tried twice.

### 2.7 Phase 5: Atlas page (corpus scale)

- A fixed neuron map from weights, the same in every run, colored by label, health or checkpoint change.
- Dead, always-on and redundant neuron lists (`FFN_OBSERVATORY_IMPROVEMENTS.md` 3.2).
- A failure map of the 133 selection rows, colored by class A, B, D. It reads selection rows only and goes through
  the split guard, so the 150-row eval and the probe split stay locked.

### 2.8 Findings strip

Rule-based captions, no LLM, generated from the same data ("L3 flips 9 to 0", "31 of 32 at clamp"). Each caption is
clickable and sets the view and selection that prove it.

---

## 3. Data to collect and calculate (84 items)

Tags: **S** small, **M** medium, **L** large effort. **C** needs a corpus run (for example the 133 selection rows).
★ marks the highest-value items.

### A. Per-token capture during `collect`

| # | Collect | Enables | Tag |
|---|---|---|---|
| 1 | The 32 selected neuron indices and codes per token and layer | Every per-token view | M |
| 2 | Pre-clamp codes for those 32 | True magnitude, Cut line | S |
| 3 | Pre-mask values and rank for the top 64 | Near-miss neurons at the top-32 cut | S |
| 4 | Signed pre-activation `h` before the squared ReLU | How far a silent neuron is from firing | S |
| 5 | Anchor bank activations, if a checkpoint enables anchors | Shared versus routed work | S |
| 6 | FFN output vector norm per token and layer | How much each layer writes | S |
| 7 | Residual norm before and after each sublayer | Scale drift through the model | S |
| 8 | Decoded token text, token class, position class (O3 labels) | Readable strip, class filters | S |
| 9 | Generated reply tokens, prompt/reply boundary, calc injection events | Scrubbing through the answer | M |
| 10 | Invocation and phase flags (cached generation versus full forward) | Correct frame alignment | S |

### B. Routing

| # | Collect or compute | Enables | Tag |
|---|---|---|---|
| 11 | All 4 router logits and the top-two margin | Router confidence on Route map | S |
| 12 | Attribution of the residual to the router choice | Why this expert was picked | M |
| 13 | Expert usage by token class | Which expert handles which kind of token | S, C |
| 14 | Route signature (6 expert choices) per token, with frequency | Rare-route flag on failures | S, C |
| 15 | Route stability across phrasing arms of one prompt | Whether wording changes the path | M |

### C. Attention and copying

| # | Collect or compute | Enables | Tag |
|---|---|---|---|
| 16 | Attention probabilities per head (top keys per query) | Attention overlay on the token strip | M |
| 17 | Pointer hit per expression digit | Copy diagnosis per position | S |
| 18 | Copy-head scalar or boost values per position | When the copy path is active | S |
| 19 | Attention entropy per head | Diffuse versus sharp heads | S |
| 20 | Join: neurons that fire when the pointer misses | Links the E038 finding to FFN neurons | M, C |

### D. Output and logits

| # | Collect or compute | Enables | Tag |
|---|---|---|---|
| 21 | Top-5 tokens, probabilities, entropy, gold margin per position | Output panel, confidence | S |
| 22 | Logit lens per layer: top-1, gold rank, margin | Layer lens | M |
| 23 | Per-component contribution (attention, FFN, anchor) to gold minus predicted ★ | Which sublayer to blame | M |
| 24 | Per-neuron signed push on gold minus predicted | Push and pull view | M |
| 25 | Class part versus within-class token part of the logit | Wrong class or wrong digit | S |
| 26 | Free versus constrained decode output, fallback events | Decode-mode comparison (E039) | M |
| 27 | Per-layer agreement with the final layer | Early-exit thresholds (roadmap 3.3) | S, C |

### E. Quantization and device

| # | Collect or compute | Enables | Tag |
|---|---|---|---|
| 28 | Saturation, boundary and quantized-to-zero flags per token | Health per token, not only totals | S |
| 29 | Clamp loss: share of pre-clamp energy flattened | Headroom metric | S |
| 30 | Integer reference codes per neuron, differences from QAT forward ★ | Parity overlay, E044 gate | M |
| 31 | Down-projection input range and accumulator headroom at shift stages | Overflow risk on device | M |
| 32 | Estimated cycles per token and layer (`compiler/estimate_kernel_cycles.py`) | Cost beside the token strip | M |
| 33 | Flash and memory bytes per bank, savings from dead columns | Pruning payoff | S |
| 34 | CEmu or on-device replay values aligned to host frames | A `[CEmu]` column | L |

### F. Counterfactual reruns

Each rerun stores only the new output and gold margin.

| # | Rerun | Enables | Tag |
|---|---|---|---|
| 35 | Clamp removed ★ | Does the clamp cost this row | S |
| 36 | Top-k at 16, 48, 64 ★ | Does the cut cost this row | S |
| 37 | Second-choice expert forced at one layer ★ | Routing sensitivity | S |
| 38 | Copy boost off | How much the copy path carries | S |
| 39 | One prompt digit swapped | Which neurons track that digit | M |
| 40 | Phrasing arm swapped ("plus", "+", "added to") | Phrasing-specific neurons | M |
| 41 | Same number at a different position | Position sensitivity | M |
| 42 | One selected neuron dropped at random, repeated | Robustness baseline for ablations | S |
| 43 | Another expert's weights applied to this token | How specialized the experts are | M |

### G. Static calculations from weights

| # | Compute | Enables | Tag |
|---|---|---|---|
| 44 | Write labels: tokens each neuron promotes and suppresses | Labels in every view | M |
| 45 | Read labels: token embeddings that most excite each neuron (direct-path approximation) | Translator left side without runs | M |
| 46 | Cross-layer alignment: neuron output to next-layer neuron input | Edges in Route map | M |
| 47 | Output-column cosine similarity | Redundant neurons | S |
| 48 | Neuron output alignment with the next router's directions | Neurons that steer routing | M |
| 49 | Neuron output alignment with copy-head query and key directions | Neurons that steer copying | M |
| 50 | Column norm, int8 range used, zero-weight count | Weight health | S |
| 51 | Similarity between the 4 experts of a layer | Whether experts differ at all | S |

### H. Corpus statistics per neuron

| # | Compute | Enables | Tag |
|---|---|---|---|
| 52 | Firing rate by token class and position class | Selectivity | S, C |
| 53 | Top activating contexts by pre-clamp value | Neuron page examples | M, C |
| 54 | Pre-clamp histogram | Distribution, clamp share | S, C |
| 55 | Firing difference between right and wrong positions, with permutation control | Error-linked neurons | M, C |
| 56 | Gradient times activation importance (an approximation) | Ranking for ablation | M, C |
| 57 | True ablation effect for the top-ranked neurons, with random controls | Causal importance | L, C |
| 58 | Rule-based badge from 44, 52, 53 (roadmap 3.1) | Semantic atlas | M, C |
| 59 | Dead, always-on, and "nonzero but never selected" lists | Capacity waste | S, C |
| 60 | Label purity score | Trust level for each badge | S, C |

### I. Population structure

| # | Compute | Enables | Tag |
|---|---|---|---|
| 61 | Co-selection counts (`coactivation.py`) | Clusters | M, C |
| 62 | Competition pairs at the top-32 cut | Which neurons displace which | M, C |
| 63 | Code overlap between tokens per layer ★ | Confusable digits | S |
| 64 | Code overlap for the same token in different contexts | Context sensitivity | S, C |
| 65 | Distinct codes used and code entropy per layer | Capacity actually used | S, C |
| 66 | Fixed 2D layout per bank from weights or co-selection | Atlas map | M |
| 67 | Linear probe: is digit identity or copy index readable from the code | Diagnostic D1 in the unified plan | M, C |
| 68 | For each failing row, the nearest correct row and their code difference | What differs from a working case | M, C |

### J. Prompt-level context

| # | Collect or compute | Enables | Tag |
|---|---|---|---|
| 69 | Right or wrong per position and failure class (A, B, D, syntax) | Failure filters | S |
| 70 | Training-coverage count for the prompt's template (O8) | Data gap versus mechanism gap | S |
| 71 | Teacher output and margin on the same prompt | Teacher-student diff | M |
| 72 | Row history and flip-flop flags across experiments (F118, F119) | Stability of a row | S |

### K. Across checkpoints and training

| # | Collect or compute | Enables | Tag |
|---|---|---|---|
| 73 | Items 52 to 54 per checkpoint, keyed by `identity.py` | Drift on the Neuron page | M, C |
| 74 | Neuron matching across branches by weight similarity | Soup and branch comparison (E043) | M |
| 75 | Weight change per neuron between checkpoints | What training moved | S |
| 76 | Gradient norm per neuron during dream rounds | What a round actually trained | L |

### L. Causal experiments

| # | Compute | Enables | Tag |
|---|---|---|---|
| 77 | Activation patching per layer, bank and neuron between minimal pairs | Workbench patching | M |
| 78 | Steering sweeps (`steering_sweep.py`) | Dose-response curves | M |
| 79 | Intervention ledger: what was tried, output change, gate result | No repeated experiments | S |

### M. Infrastructure that keeps it honest

| # | Add | Why | Tag |
|---|---|---|---|
| 80 | Provenance label (`[host]`, `[host-int]`, estimate) and method version on every derived number | Estimates never shown as measurements | S |
| 81 | Sparse frame storage with capture budgets | Corpus runs stay small and fast | M |
| 82 | Split guard on all corpus-derived statistics | Eval and probe rows stay locked | S |
| 83 | Noise floor per metric (O40) | Differences below noise are grayed out | M |
| 84 | Cache keyed by checkpoint and tokenizer fingerprint | Stale labels cannot leak across models | S |

Cautions:
- Item 55 tests 6,144 neurons at once and will produce false positives unless the permutation control is enforced
  and hits are confirmed on rows not used to find them.
- Items 34 and 76 are expensive enough to defer until a result asks for them.

---

## 4. Capture tiers

So that `collect` does not get slow:

| Tier | When | Items |
|---|---|---|
| Always on | Every `collect` | 1, 2, 8, 11, 21, 28 |
| On request | One prompt, triggered from Explore | Groups C, D and F |
| Background jobs | Corpus scale, through the existing jobs system | Groups H, I and K |

Group G is computed once per checkpoint and cached (item 84).

---

## 5. Look and feel fixes for the two current graphs

These apply to the Bank grid view and are worth doing regardless of the larger plan.

1. **Honest discrete encoding.** A single prompt gives only a few distinct values, so use a stepped legend
   ("fired on 1 of 3, 2 of 3, 3 of 3 tokens") in one hue instead of a 5-stop gradient. Zero cells become a faint
   dot with no number. Red is reserved for saturation or clamp.
2. **One grid, linked views.** The 2D heatmap uses the same 16 x 16 layout as 3D, with axis ticks. Hover in one
   view highlights the neuron in the other. The pinned neuron is outlined in both.
3. **A calmer 3D view.** Orthographic camera with Iso, Top and Side presets. Height capped so bars read as blocks
   and not spikes. Nothing drawn for zeros. Height and color show different metrics. Bars in front of the hovered
   bar fade. Floor grid sized to the bank, camera auto-fits so nothing clips.
4. **Arrange by index or by value.** Sorting by value turns the scatter into a staircase, with a small histogram
   strip ("182 silent, 14 fired on all tokens").
5. **Show which tokens.** Each cell splits into one stripe per token, and each 3D bar becomes a stack of slabs,
   lit or dim, so a count of 3 reads as "fired on 1, 3 and +". Needs Phase 0 frames.
6. **Inspector cleanup.** "3 / 3 tokens, saturated (3.98)" instead of six lines that repeat each other.

---

## 6. Build order and what would change it

Order: Phase 0 (capture) → Phase 1 (views) → Phase 2 (settings and links) → Phase 3 (Neuron page) → Phase 4
(Workbench) → Phase 5 (Atlas). Section 5 fixes can ship at any point.

- Phase 0 cannot be skipped: every lens needs real per-token data.
- If the near-binary finding (section 1.1) holds on the 133 rows, Cut line, Active set and Code overlap become the
  most important views. If it does not hold, magnitude-based encodings matter more.
- If suspects are already known (for example from E038), the Workbench can move ahead of some views.
- If the next experiments are about checkpoint comparison (E040 arms, E043 soups), the checkpoint diff and Atlas
  move up.

---

## 7. Left out on purpose

- Camera-inside "planetarium" shells: the fixed map in Atlas gives the same benefit without the novelty cost.
- UMAP or clustering on single prompts: 17 tokens is too little data.
- Full weight-matrix heatmap: write labels (item 44) carry the useful part.
- Animated training time-lapse: the checkpoint comparison in the diff mode covers it.
- Hidden-state trajectory plots: Layer lens answers the same question in readable form.

---

## 8. Appendices: earlier idea sets from this session

Kept for reference. The plan in section 2 draws on all of them.

### 8.1 First pass, before reading the repo

1. **Neuron Atlas.** 2D map of neurons by behavior. Color = token class, size = ablation impact, ring = INT8
   clamped. Click for a card.
2. **Layer Write View.** Logit lens per layer, cell = top token the FFN pushes up.
3. **Reordered Weight Matrix.** Co-clustered diverging heatmap of the weights with INT8 overlays.
4. **Trajectory Space.** Each prompt as a path through hidden-state PCA space across layers.
5. **Causal Graph with Live Ablation.** Neurons in layer slabs, edges weighted by attribution, ablate toggles.

### 8.2 Second pass, after reading the repo

1. **Token Timeline** (now a view in 2.3).
2. **Model Map with routing paths** (now Route map).
3. **Behavior Map**: neurons laid out by co-activation, dead neurons in one pile (now Atlas).
4. **Layer Lens** (now a view in 2.3).
5. **Explain-This-Token**: attribution ranking with ablate, clamp and scale (now Push and pull plus Workbench).

Note: this pass assumed per-token frames were already captured. See 1.3.

### 8.3 "Smarter" pass

1. **Write labels in every cell**: what token each neuron pushes (item 44).
2. **Signed contribution**: bars above and below the floor (Push and pull).
3. **Fingerprint glyphs**: a mini per-token strip inside each cell (section 5, fix 5, and Token timeline).
4. **Surprise instead of raw value**: z-score against a baseline run (a Compare option in 2.4).
5. **Calculator health rings**: headroom before clamping (Cut line and items 28, 29).

### 8.4 Creative pass

1. **Translator Sankey** (now a view in 2.3).
2. **Planetarium**: fixed star map with constellations (the fixed-map part lives in Atlas; shells left out).
3. **Mixing Desk**: draggable bars that rerun the model (Workbench).
4. **Play-by-Play captions** (Findings strip).
5. **Training Time-Lapse** (folded into checkpoint comparison).
6. **Prompt Galaxy**: one point per eval row by activation pattern (now the failure map in Atlas, on selection rows).

### 8.5 The three product directions considered

| | A Trace | B Workbench | C Atlas |
|---|---|---|---|
| Question | Why this token? | Is it the cause? | What is in the model? |
| Evidence type | Correlational | Causal, with control | Statistical |
| Works on single-prompt runs | Yes, after Phase 0 | Yes | No, needs corpus runs |
| New backend | Small | Large | Medium |

The plan combines all three: A is Explore (Phases 0 to 2), C contributes the Neuron page and Atlas (Phases 3 and
5), B is the Workbench (Phase 4).

---

## 9. Addendum (2026-11-14): independent scenes and lenses

### 9.1 Structure change

3D and 2D no longer show the same data. Explore has two independent pickers:

- **3D scene**: shows where. Structure or shape across the whole model or the whole prompt.
- **2D lens**: shows what. A precise, readable answer to one question.

They are linked only by the shared selection (run, token, layer and expert, neuron, comparison target). Any scene
can be open with any lens, a lens can be used with no scene at all, and several lenses can be pinned at once.
A "Suggested with this" side panel offers pairings (9.5) as one-click chips. Nothing may exist only in 3D: the
viewer rule that 2D works without three.js or WebGL stays, so every scene has a flat lens that carries its facts.

```
┌ TOKEN STRIP ─────────────────────────────────────────────────────────┐
├ SCENE (3D) [Margin terrain ▾] ───┬ LENS (2D) [Cut line ▾]  [+ pin] ──┤
│                                  │                                   │
│                                  ├ SUGGESTED WITH THIS ──────────────┤
│                                  │ [Waterfall] [Layer lens] [Copy mx]│
└──────────────────────────────────┴───────────────────────────────────┘
```

### 9.2 3D scenes

| Scene | Shows | Needs |
|---|---|---|
| Model Stage | Six layer slabs x four expert tiles, the selected token's route as a line, its 192 active neurons as lit points (color = signed push, size = pre-clamp magnitude), optional cross-layer edges, animated by playback | 1, 2, 11, 24, 46 |
| Margin Terrain | Surface over token position x model depth (L0 attention to L5 FFN). Height = running gold-minus-predicted margin. A wrong digit is a valley that opens at one component | 85 |
| Code Space | Every token as a point placed by similarity of its 32-neuron set at the chosen layer (deterministic MDS). Layer slider regroups points. Wrong positions ringed | 63, 86 |
| What-If Tree | The real run as a trunk through six layers, each counterfactual rerun as a branch leaving at the layer it changes. Branch color = fixed, unchanged or broken | 35 to 43, 89 |
| Copy Bridge | Prompt and reply on a line, attention arcs from each reply digit to prompt tokens, depth separates layers and heads, expected source dashed | 16, 17, 88 |
| Device Twin | Flash layout as blocks per bank sized by bytes. Blocks read for the current token light up. Never-used columns gray | 32, 33, 92 |
| Layer-Token Skyline | Bar field over token x layer (both ordered). Height = a chosen per-token metric: clamp loss, FFN output norm, router margin or cycles | 6, 11, 29, 103 |
| Route Bundle | Every token's route drawn at once through the 6 x 4 lattice. Tube thickness = tokens sharing that segment, color = token class | 13, 14, 102 |
| Cut Tower | Rank x token x pre-clamp value for one bank, with a plane at the clamp (255) and a wall at rank 32 | 2, 3 |
| Checkpoint Strata | Margin Terrain of checkpoint B minus checkpoint A, or stacked terrains for several checkpoints | 85, 105 |
| Failure Galaxy | Each selection row as a point placed by its code signature at the failing position, colored by class A, B, D. Selection rows only, through the split guard | 69, 104 |

Margin Terrain, Skyline and Cut Tower have ordered axes on both sides, so the surface shape is meaningful. The
current neuron grid does not have that property.

### 9.3 2D lenses for one prompt

| Lens | Question | Needs |
|---|---|---|
| Route map | Which expert per layer, how sure was the router | 11 |
| Active set | Which 192 neurons fired and what they write | 1, 44 |
| Cut line | What top-32 dropped and what the clamp flattened | 2, 3 |
| Token timeline | When each neuron fires across prompt and reply | 1 |
| Layer lens | At which layer the prediction turns | 22 |
| Waterfall (Push and pull) | Which neurons pushed gold or the wrong token | 24 |
| Translator | Fired on which tokens, writes which tokens | 1, 44 |
| Code overlap matrix | Which tokens share a code at this layer | 63 |
| Membership strip | For two tokens: shared, only A, only B neurons | 1, 44 |
| Copy matrix | Reply digits x prompt digits, expected cell outlined | 16, 88 |
| Router confidence strip | Token x layer grid of routing margin, low margins flagged | 11 |
| Clamp ledger | Per token and layer: of 32 active, how many at ceiling, at boundary, below | 28, 29 |
| Near-miss board | Neurons at ranks 33 to 40 and who beat them | 3, 62 |
| Seat tenure | Which neurons keep their seat across consecutive tokens, and code churn | 1, 94 |
| Margin sparkline | Gold margin along the reply, minimum marked | 21 |
| Component share | Attention versus FFN share of the margin per layer | 23, 98 |
| Top-k sensitivity curve | Margin as a function of k | 100 |
| Parity diff | Token x layer count of host versus host-int code mismatches | 30 |
| Prompt diff | Two aligned prompts: per position and layer, how much their codes differ | 101 |
| Cost chart | Estimated cycles per token by kernel stage | 93 |
| Branch diff | For one What-If branch: output diff, margin change, downstream code change | 89, 90 |
| Bank grid | Find one neuron by index (today's view, fixed 16 x 16) | existing |

### 9.4 2D lenses for corpus runs

| Lens | Question | Needs |
|---|---|---|
| Selectivity heatmap | Neuron x token class firing rate, sorted into blocks | 52 |
| Digit confusion matrix | Gold digit versus emitted digit, click a cell for its rows | 95 |
| Error by digit position | Accuracy by digit index within a number and by number length | 96 |
| Settle-depth histogram | At which layer each token's top-1 stops changing | 27, 97 |
| Route alluvial | Token classes flowing through expert choices layer by layer | 13, 14, 102 |
| Expert specialization | Expert x token class usage, plus expert similarity | 13, 51 |
| Redundancy matrix | Reordered similarity of output columns in a bank | 47 |
| Code capacity | Distinct codes and code entropy per layer | 65 |
| Probe accuracy by layer | Is digit identity or copy index readable from the code | 67 |
| Pre-activation ridges | Distribution of `h` per layer with firing threshold and clamp marked | 4, 54 |
| Ablation calibration scatter | Predicted effect (gradient x activation) versus true ablation effect | 56, 57, 99 |
| Dose-response curve | Margin versus scale factor for one neuron | 78 |
| Coverage versus failure | Training-coverage count against correctness | 70 |
| Row flip grid | Selection rows x experiments, right or wrong | 72 |
| Checkpoint slopes | Failure-class counts and neuron firing rates across checkpoints | 73 |

Any lens can also be shown as **small multiples**: the same lens repeated across the six layers or across several
prompts (item 107).

### 9.5 Suggested pairings (shown as chips, never forced)

| When this is open | Suggest | Why |
|---|---|---|
| Margin Terrain | Waterfall, Layer lens | Open the valley's component into neurons |
| Code Space | Membership strip, Code overlap matrix | Name the neurons that separate two points |
| What-If Tree | Branch diff, Top-k sensitivity curve | Read what a branch changed |
| Copy Bridge | Copy matrix, Layer lens | Exact source and rank per digit |
| Device Twin | Cost chart, Parity diff | Cost and integer agreement per token |
| Skyline | Clamp ledger, Router confidence strip | Read the tall bars exactly |
| Route Bundle | Route alluvial, Expert specialization | Counts behind the tubes |
| Cut Tower | Cut line, Near-miss board | One token's slice of the tower |
| Checkpoint Strata | Checkpoint slopes, Row flip grid | Which rows and neurons moved |
| Failure Galaxy | Digit confusion matrix, Error by digit position | What a cluster has in common |
| A wrong reply digit is selected | Copy matrix, Waterfall, Cut line | The three fastest diagnostics |

Suggestions are also context driven: selecting a token with a low router margin suggests the Router confidence
strip, and selecting a saturated neuron suggests the Clamp ledger.

### 9.6 Data and functionality items 85 to 110

| # | Collect, compute or build | Feeds | Tag |
|---|---|---|---|
| 85 | Running margin per component at every position | Margin Terrain | M |
| 86 | Deterministic MDS coordinates of token codes per layer | Code Space | S |
| 87 | Neighbor preservation between layers (do tokens close at L2 stay close at L3) | Code Space, finds the merging layer | S |
| 88 | Expected copy source per reply digit and its attention rank per head | Copy Bridge, Copy matrix | M |
| 89 | Rerun manifest: each counterfactual's output, margin change, edit distance to gold | What-If Tree | M |
| 90 | Downstream code change per rerun, per later layer | Branch diff | S |
| 91 | Greedy search for the smallest intervention set that yields gold (a search result, not an explanation) | What-If Tree, Workbench | M |
| 92 | Flash byte range per bank and column, read counts per token | Device Twin | M |
| 93 | Cycle estimate per token split by kernel stage (labeled estimate) | Cost chart | M |
| 94 | Code churn between consecutive tokens per layer | Seat tenure | S |
| 95 | Digit confusion counts, gold versus emitted | Digit confusion matrix | S, C |
| 96 | Accuracy by digit index within a number and by number length | Error by digit position | S, C |
| 97 | Settle layer per token | Settle-depth histogram | S |
| 98 | Attention versus FFN share of the margin per layer | Component share | S |
| 99 | Rank agreement between gradient x activation and true ablation | Ablation calibration scatter | M, C |
| 100 | Margin as a function of k, k from 8 to 64 | Top-k sensitivity curve | S |
| 101 | Per-position code overlap between two aligned prompts (`prompt_alignment.py`) | Prompt diff | M |
| 102 | Expert-to-expert transition counts between layers, by token class | Route Bundle, Route alluvial | S, C |
| 103 | Token x layer grid of FFN output norm, clamp loss, router margin, cycles | Skyline | S |
| 104 | Code signature per row at the failing position | Failure Galaxy | M, C |
| 105 | Margin terrain difference between two checkpoints | Checkpoint Strata | M |
| 106 | Pairing rules table and context triggers | Suggested panel | S |
| 107 | Batch fetch of one lens across layers or prompts | Small multiples | M |
| 108 | Evidence board: pin any graph state with a caption, export as markdown with links (`notebook_export.py`) | Writing up findings | M |
| 109 | Neuron notes and tags, stored against the checkpoint fingerprint | Shared memory across sessions | S |
| 110 | Neuron query bar: "writes X and fires on Y and clamp share above Z" | Finding neurons without browsing | M |

### 9.7 Ranking and an experiment

Scenes, by value: Margin Terrain (most rigorous, best default), What-If Tree (fastest route to a fix candidate),
Code Space (cheapest test of the confusable-code hypothesis), Skyline (best general overview), Copy Bridge
(depends on attention capture, not yet verified on this checkpoint), Device Twin (most ECLIPSE-specific).

Standalone lenses, by value for Stage 3: Digit confusion matrix and Error by digit position (they describe the
class A failure directly, for example `351+90` for `351+905`), Clamp ledger, Copy matrix, Ablation calibration
scatter (it tells you whether the cheap importance ranking can be trusted).

Experiment worth running first: `collect` on the 133 selection rows with the current checkpoint, then check in
`stats.sqlite` what share of firings sit at 3.984375. That decides how much weight the code-based views deserve.

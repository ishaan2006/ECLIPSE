# FFN Observatory: full catalog of 2D and 3D graph ideas

Written 2026-11-14. Companion to `FFN_OBSERVATORY_VIEW_IDEAS.md` (the plan and the numbered data list).
Status: ideas only, nothing built.

How to read the Origin column:
- **P** proven: the form exists in other interpretability tools (sources in section 1).
- **A** adapted: a known form, changed to fit this model.
- **N** new: I did not find it in the searches listed in section 1. That is not proof nobody has done it.

Facts this catalog relies on (verified in the repo, see the plan file section 1): 6 layers x 4 routed experts x 256
neurons, top-1 routing, `relu(h)` squared then top-32 then clamp to uint8 codes at scale 64, and on the one run
checked nearly every firing neuron sits at the clamp. Per-token frames are not captured yet (Phase 0 of the plan).

---

## 1. What the research turned up, and what it changes

| Finding from existing work | Source | What it means here |
|---|---|---|
| An interactive tool can show only the important part of the input-to-output information flow, with a threshold that makes the graph denser or sparser, then attribute each block to heads and FFN neurons | LM Transparency Tool, arXiv 2404.07004 | The flow-graph form with an importance slider is proven. Add it as a lens (L30). |
| Attribution graphs trace the steps behind one output, and the public frontend lets people explore, annotate, share, and test by modifying feature values | Anthropic circuit tracing release, anthropic.com/research/open-source-circuit-tracing | Annotate, share and intervene are expected features. On large models this needs trained transcoders. |
| Token-level routing views use color-coded tokens per expert and average expert weights across layers, and are used to spot under-used experts and routing collapse | MixtureKit, arXiv 2512.12121 | Expert-colored text (L31) and a routing load chart (C17) are standard and cheap. |
| A per-token map with one row per layer showing which experts fired, plus the same map summed over the prompt | "fTRI" maps, arXiv 2502.11096 | Same idea one level down: one row per layer showing which 32 of 256 neurons fired (L32, the code print). |
| An animated token-by-token routing view with a cumulative heatmap; for a short prompt about a quarter of experts never fire, and a different set goes quiet on another prompt | martinalderson.com/posts/moe-expert-routing-visualization | Testable here at neuron level (experiment X5, lens C18). |
| PCA scatter of token representations colored by top-1 expert, to judge how cleanly the router separates tokens | L2R, arXiv 2601.21349 | Routing Geometry scene (S18). |
| Expert specialization measured as the share of a domain's tokens sent to an expert, compared with a uniform baseline | arXiv 2603.05806 | With 4 experts and top-1 the baseline is 25%. Use it in C6. |
| Binary sparse coders add a binarisation step after TopK. Binarising raises the number of very high frequency features, and scores look worse once adjusted for frequency | Binary Sparse Coding, arXiv 2509.25596 | This FFN is close to that design by construction. Watch for always-firing neurons (C16) and weight label quality by frequency (C19). |
| TopK sparse coders need active measures against dead latents | Scaling and evaluating sparse autoencoders, arXiv 2406.04093 | Dead and near-dead neuron tracking is a first-class view, not an afterthought (C16). |
| A two-neuron scatter over a dataset shows common activation combinations and saturation | lesswrong.com/posts/oGEPwK6bvPNcEfD74 | Neuron pair plot on pre-clamp values (L33). |

The main consequence: **this FFN is already a top-k sparse code (32 of 256), nearly binary after the clamp.** Tools
built for sparse-autoencoder features (feature dashboards, attribution graphs) can be pointed at the raw neurons
of this model with no extra dictionary training. I did not find a tool that does this for a top-k FFN with routed
experts and an integer clamp, so that combination is where the observatory can be original.

---

## 2. 3D scenes

| # | Scene | Form | Shows | Origin |
|---|---|---|---|---|
| S1 | Model Stage | Slabs and tiles | Six layers x four experts, the token's route, its 192 active neurons | A |
| S2 | Margin Terrain | Surface | Running gold-minus-predicted margin over token x depth. A wrong digit is a valley | N |
| S3 | Code Space | Point cloud | Tokens placed by similarity of their 32-neuron sets, layer slider | A |
| S4 | What-If Tree | Branching tree | Real run as trunk, each counterfactual rerun as a branch, colored by outcome | N |
| S5 | Copy Bridge | Arcs | Attention from each reply digit to prompt tokens, expected source dashed | A |
| S6 | Device Twin | Memory blocks | Flash layout per bank, blocks light up as they are read, unused columns gray | N |
| S7 | Layer-Token Skyline | Bar field | Token x layer, height = clamp loss, output norm, router margin or cycles | A |
| S8 | Route Bundle | Tubes | All tokens' routes at once, thickness = tokens sharing a segment | A |
| S9 | Cut Tower | Bars with planes | Rank x token x pre-clamp value, clamp plane and top-32 wall | N |
| S10 | Checkpoint Strata | Stacked surfaces | Margin Terrain of one checkpoint minus another | N |
| S11 | Failure Galaxy | Point cloud | Selection rows by code signature, colored by failure class | A |
| S12 | The Loom | Threads | Tokens as threads through expert eyelets. Threads fuse when their codes match | N |
| S13 | The Lantern | Stacked rings | Each layer a ring of 256 ordered by write label, chords to the next ring | N |
| S14 | The Scale | Physical balance | Gold versus predicted pans, each neuron a weight, lift one to ablate | N |
| S15 | Replay Theater | Animation | One generation step played stage by stage, copied digits travel as couriers | A |
| S16 | Neuron Atlas | Fixed map with depth | Every neuron at a permanent position from weights, layer as depth | P |
| S17 | Attribution Graph 3D | Layered graph | Pruned graph of prompt tokens, raw neurons and output, layers as depth | A |
| S18 | Routing Geometry | Point cloud with regions | Router inputs in PCA space colored by chosen expert, decision regions shaded | P |
| S19 | Route Landscape | Lattice | All 4,096 possible routes for one token as a 6-level lattice, lit where the output is correct | N |
| S20 | Parity Ghost | Two overlaid stages | QAT forward and integer reference drawn translucent together, disagreements glow | N |

## 3. 2D lenses for one prompt

| # | Lens | Form | Question | Origin |
|---|---|---|---|---|
| L1 | Route map | 6 x 4 tiles | Which expert per layer, how sure was the router | P |
| L2 | Active set | Chips | Which 192 neurons fired and what they write | A |
| L3 | Cut line | Sorted bars with two thresholds | What top-32 dropped and what the clamp flattened | N |
| L4 | Token timeline | Raster | When each neuron fires across prompt and reply | P |
| L5 | Layer lens | Grid of decoded tokens | At which layer the prediction turns | P |
| L6 | Waterfall | Signed bars | Which neurons pushed gold or the wrong token | P |
| L7 | Translator | Sankey | Fired on which tokens, writes which tokens | A |
| L8 | Code overlap matrix | Matrix | Which tokens share a code at this layer | A |
| L9 | Membership strip | Three-color strip | For two tokens: shared, only A, only B neurons | A |
| L10 | Copy matrix | Matrix | Reply digits x prompt digits, expected cell outlined | A |
| L11 | Router confidence strip | Grid | Routing margin per token and layer | A |
| L12 | Clamp ledger | Stacked bars | Of 32 active: at ceiling, at boundary, below | N |
| L13 | Near-miss board | Ranked list | Neurons at ranks 33 to 40 and who beat them | N |
| L14 | Seat tenure | Gantt | Which neurons keep firing across consecutive tokens | N |
| L15 | Margin sparkline | Line | Confidence along the reply | P |
| L16 | Component share | Stacked bars | Attention versus FFN share of the margin per layer | P |
| L17 | Top-k sensitivity curve | Line | Margin as k changes | N |
| L18 | Parity diff | Grid | Where integer reference and QAT forward disagree | N |
| L19 | Prompt diff | Aligned strips | Where two prompts diverge in their codes | A |
| L20 | Cost chart | Stacked timeline | Estimated cycles per token by kernel stage | N |
| L21 | Branch diff | Text diff plus bars | What one What-If branch changed | N |
| L22 | Bank grid | 16 x 16 grid | Find one neuron by index (today's view, fixed) | P |
| L23 | Barcode stack | Barcodes | Each token's 256-bit code, stacked in reading order | A |
| L24 | Waterline | Dot strip with two lines | Neurons between the top-32 cut and the clamp lid | N |
| L25 | Subway map | Transit map | Token classes as lines through 24 bank stations | N |
| L26 | Text is the chart | Annotated text | Margin underlines and copy arcs drawn on the reply | A |
| L27 | Token glyphs | Six-spoke stars | One star per token, a collapsed spoke marks the failing layer | N |
| L28 | Scale (flat) | Balance beam | 2D form of S14 for the Workbench | N |
| L29 | Raw-neuron attribution graph | Pruned graph | Steps behind one output, on raw neurons, annotatable | A |
| L30 | Flow graph with threshold | Graph with slider | Important information flow only, denser or sparser on demand | P |
| L31 | Expert-colored text | Colored tokens | Which expert handled each token at a chosen layer | P |
| L32 | Code print | 6 rows x 256 | The token's full pattern across all layers in one image | A |
| L33 | Neuron pair plot | Hexbin | How two neurons' pre-clamp values combine | P |
| L34 | Route ballot | Table of 4,096 routes summarized | How many routes give the right token, and where the chosen one ranks | N |

## 4. 2D lenses for corpus runs

| # | Lens | Question | Origin |
|---|---|---|---|
| C1 | Selectivity heatmap | Neuron x token class firing rate | P |
| C2 | Digit confusion matrix | Gold digit versus emitted digit | P |
| C3 | Error by digit position | Accuracy by digit index and number length | A |
| C4 | Settle-depth histogram | Layer where each token's top-1 stops changing | P |
| C5 | Route alluvial | Token classes flowing through expert choices | A |
| C6 | Expert specialization | Share of each token class per expert, against the 25% uniform baseline | P |
| C7 | Redundancy matrix | Similar output columns in a bank | P |
| C8 | Code capacity | Distinct codes and code entropy per layer | N |
| C9 | Probe accuracy by layer | Is digit identity readable from the code | P |
| C10 | Pre-activation ridges | Distribution of `h` per layer, threshold and clamp marked | A |
| C11 | Ablation calibration scatter | Predicted versus true ablation effect | A |
| C12 | Dose-response curve | Margin versus scale factor for one neuron | P |
| C13 | Coverage versus failure | Training coverage against correctness | A |
| C14 | Row flip grid | Selection rows x experiments, right or wrong | A |
| C15 | Checkpoint slopes | Failure counts and firing rates across checkpoints | A |
| C16 | Firing-frequency spectrum | Log histogram of firing rates with dead and always-on bands | P |
| C17 | Routing load | Tokens per expert per layer, collapse warning | P |
| C18 | Dormant-set chart | Which neurons stay silent per prompt, and whether it is the same set each time | A |
| C19 | Label quality by frequency | Label purity against firing rate | A |
| C20 | Feature dashboard per neuron | Top contexts, write labels, histogram (the Neuron page) | P |

Any lens can be shown as small multiples across the six layers or across prompts.

---

## 5. Where the observatory can do something new

1. **Raw-neuron attribution graphs (L29, S17).** Other tools need a trained dictionary to get sparse units. Here the
   FFN's own neurons are the sparse units, so the graph is exact for the FFN path with no reconstruction error
   term. Attention and the copy path still need their own nodes.
2. **Seeing the selection contest (L3, L13, L24, S9).** The top-32 cut and the clamp are two thresholds acting on
   the same values. Showing winners, near misses and flattened values together is specific to this design.
3. **Exhaustive route enumeration (S19, L34).** With 4 experts and 6 layers there are 4^6 = 4,096 routes for a
   token. That is small enough to run every one and ask whether the router's choice was a good one. Most
   mixture-of-experts models are far too large for this.
4. **Code fusion (S12, L8, L23).** Tracking when two tokens' codes become identical as depth increases, as a direct
   picture of information loss.
5. **Three-domain parity (S20, L18, S6).** The same token shown as `[host]`, `[host-int]` and eventually `[CEmu]`,
   with interpretability and device cost on one screen.

---

## 6. Experiments worth running

All on selection rows only, through the split guard. Each one changes which views matter.

| # | Experiment | How | What it decides |
|---|---|---|---|
| X1 | Near-binary check | `collect` on the 133 selection rows, then the share of firings at 3.984375 from `stats.sqlite` | Whether the single-prompt finding generalizes |
| X2 | Binarize test | Replace every nonzero code with 255 and rerun the selection rows | If accuracy is unchanged, magnitude carries nothing and the code views are complete |
| X3 | Oracle route | For the wrong position of each failing row, try all 4,096 routes | An upper bound on what better routing could fix (like the oracle-copy ceiling) |
| X4 | Digit code overlap | Jaccard overlap of digit codes per layer, class A failures versus correct rows | Tests the confusable-code hypothesis |
| X5 | Dormant sets | Per prompt, list silent neurons and compare the sets across prompts | Whether silence is fixed (prunable) or prompt-dependent |
| X6 | Frequency spectrum | Firing rate of all 6,144 neurons | How many are dead, rare or always on |
| X7 | Clamp-off and k sweep | Rerun selection rows with the clamp removed and with k at 16, 48, 64 | Whether the clamp or the cut costs accuracy |

X1, X6 and part of X5 need only the current `collect`. X2, X3, X4 and X7 need Phase 0 capture or small hooks.

---

## 7. New data items (continuing the numbered list in the plan file)

| # | Collect or compute | Feeds |
|---|---|---|
| 111 | Per-neuron edge weights for the raw-neuron attribution graph, with pruning threshold | L29, S17, L30 |
| 112 | Graph annotations: node labels and notes saved with the checkpoint fingerprint | L29 |
| 113 | Router input vectors and their PCA coordinates per layer | S18 |
| 114 | Outcome of all 4,096 routes for a chosen position (output token, margin) | S19, L34, X3 |
| 115 | Firing rate per neuron over the corpus, with dead and always-on flags | C16, C19 |
| 116 | Silent-neuron set per prompt and overlap of those sets between prompts | C18, X5 |
| 117 | Tokens per expert per layer and a collapse indicator | C17 |
| 118 | Accuracy with all nonzero codes forced to one value | X2 |
| 119 | Pre-clamp value pairs for chosen neuron pairs | L33 |
| 120 | Integer-reference frames aligned to QAT frames per token | S20, L18 |

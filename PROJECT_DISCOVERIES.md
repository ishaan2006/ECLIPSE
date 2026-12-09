# ECLIPSE: discoveries and original work so far

Evidence reviewed through **2026-11-14**, repository snapshot `deeedbe`.

ECLIPSE has produced an integer neural-network inference stack for the eZ80 calculator environment, a small hybrid language model, and an observatory for inspecting and intervening on its routed feed-forward networks. The most interesting findings connect those pieces: how a severely constrained model represents information, where it loses arithmetic accuracy, and which optimizations actually survive measurement.

This document records discoveries made **within this project**. It does not establish that nobody else has made a similar discovery. The repository supports original implementations and experiments; a worldwide priority claim would require a separate prior-art review. Existing ideas such as quantization-aware training, mixture of experts, constrained decoding, and pointer networks are not claimed as inventions here.

## How to read the evidence

- `[host]`: training, inference, or analysis on the host computer, including float/QAT models.
- `[host-int]`: the Python integer reference on the host.
- `[CEmu-standin-rom]`: the emulator with the stand-in OS 5.3 ROM.
- `[device]`: the physical calculator. **No physical-device results are established here.**
- `[ESTIMATE]`: a prediction, not a measured runtime.

Many Stage 3 experiments reuse a **133-row selection split** and one checkpoint. These are useful development measurements, not independent final test results. An unchanged total score does not establish identical replies or identical per-row correctness. Results from different decode modes must not be combined as if they were the same experiment.

The older [discovery digest](docs/DISCOVERIES.md) remains useful for detailed engineering history, but some of its open questions have since been resolved. Later evidence is cited below. This review also found reporting defects in the recent X-series; those are separated from supported findings near the end.

## 1. The small model behaves much more like a sparse selection system than its activation precision suggests

### Almost every selected FFN activation is saturated

**Observation `[host]`:** X01 counted **1,058,143 of 1,075,392 selected activations, or 98.40%, at code 255**. Layers 2–5 were fully saturated in this teacher-forced sample. X05 found zero selected activations rounded down to zero; saturation, rather than underflow, dominated this part of the model.

**Intervention `[host]`:** X15 replaced every nonzero activation code with 255. The arithmetic selection score remained **76/133**, although syntax-valid counts changed from 129 to 130. This is evidence that most of the remaining activation-magnitude variation can be removed without reducing this aggregate score.

**Why it matters:** the identities of the selected neurons may carry more useful information than their individual amplitudes in this checkpoint. That opens a concrete research direction: represent and execute the sparse winner set efficiently.

**Limit:** this does not make the weights binary, prove bit-exact equivalence, or establish that activation magnitude never matters on other inputs.

Evidence: [X01](experiments/X01_clamp_share/conclusions.md), [X05](experiments/X05_precision_loss/conclusions.md), [X15 counts](experiments/X15_binarize/results.csv).

### The winner set and its scale still matter enormously

The same model is highly sensitive to interventions that change which neurons win or change the FFN output scale:

| Intervention `[host]` | Correct rows / 133 |
| --- | ---: |
| Trained top-32 baseline | 76 |
| Top-8 / top-16 / top-24 | 5 / 32 / 60 |
| Top-48 / top-64 | 53 / 26 |
| Random 32 neurons, three seeds | 6 / 8 / 7 |
| Scale FFN output by 0.5 / 2 | 31 / 17 |
| Remove activation clamp | 0 |

The clamp-removal arm also produced **zero syntax-valid replies**. Saturation is part of the operating regime learned by this model; simply removing it is destructive. Increasing inference-time capacity by raising top-k also fails because it changes the computation learned during training.

Near-miss substitutions were nonmonotonic: swapping 1, 2, 4, or 8 winners scored **65, 75, 66, and 62**. This is limited tolerance to some perturbations, not a smooth degradation law.

Evidence: [X16](experiments/X16_scale/conclusions.md), [X17](experiments/X17_clamp_off/conclusions.md), [X18](experiments/X18_topk_sweep/conclusions.md), [X19](experiments/X19_random_32/conclusions.md), [X20](experiments/X20_near_miss_swap/conclusions.md).

## 2. Alternative expert routes can rescue many errors without changing weights

**Observation `[host]`:** X24 enumerated all **4^6 = 4,096 expert combinations** at one position: the first generated position that diverged from the gold expression. It then decoded the continuation and checked the arithmetic result.

At least one route rescued **47 of 57 failing rows**, or **82.5%**. Excluding the one row without a gold calculation span gives **47/56 = 83.9%**.

This is one of the project's strongest intervention results. The existing weights can produce correct continuations for many cases that fail under the native route. It motivates learning better route selection or testing limited route search.

**Crucial limit:** this is an **oracle-assisted rescue experiment**. Gold information identifies the intervention position and selects successful routes. It is not a deployable router, a demonstrated runtime accuracy gain, or proof that every rescued error originates exclusively in the router. Changing a route perturbs the whole subsequent computation.

Other interventions confirm that arbitrary routes are disastrous: forcing the same expert everywhere scored **1, 0, 0, 0** for the four choices; random routing scored **1, 1, 0**; choosing the second-ranked expert everywhere scored **0**. The native routes are useful even though better routes exist for particular failures.

Evidence: [X24 counts](experiments/X24_all_4096_routes_at_failure_position/results.csv), [search implementation](tools/ffn_observatory/research/route_skip_experiments.py), [X21](experiments/X21_always_expert_e/conclusions.md), [X22](experiments/X22_random_expert/conclusions.md), [X23](experiments/X23_second_choice_expert/conclusions.md).

## 3. Some late FFN computation may be avoidable

**Observation `[host]`:** skipping the FFN in layers 0 through 5 individually produced **1, 47, 50, 70, 78, and 75 correct rows**, respectively, against the 76-row baseline. Early FFNs were much more consequential on this split.

Skipping **both layer-4 and layer-5 FFNs on generated suffix tokens** preserved **76/133** in X28. This is a concrete lead for reducing inference work.

**Limit:** these are FFN skips, not removal of entire recurrent layers. Layer 5 alone actually lost one correct row in aggregate. Matching 76/133 does not establish identical answers, broad safety, or a measured speedup. End-to-end integer and emulator timing remain necessary.

Evidence: [X27](experiments/X27_skip_one_layer_ffn/conclusions.md), [X28 counts](experiments/X28_early_exit_suffix_layers_4_5/results.csv).

## 4. Arithmetic failure is often a problem of expressing the right calculation

### A correct calculator tool cannot repair an incorrectly written expression

**Observation `[host]`:** the arithmetic-pivot teacher achieved **98.0% expression-answer accuracy** and **99.3% valid syntax** on the 150-row arithmetic evaluation. The student achieved **59.3% accuracy** despite **98.7% valid syntax**. Of its 61 wrong rows, 41 were classified as copying errors alone, and another 12 combined copying with operator or structural errors.

The C arithmetic evaluator itself matched the host on **311/311 golden vectors `[CEmu-standin-rom]`**. The difficult boundary is therefore getting the model to write the intended expression; executing that expression correctly is a separately verified component.

X46 adds a useful diagnostic `[host]`: **48/56 failing rows with calculation spans** still had an argmax error when supplied with the correct preceding expression tokens. Most of these failures were present under correct history, so accumulated generation drift is not a sufficient explanation.

Evidence: [earlier digest and E036 evidence pointers](docs/DISCOVERIES.md#43-results-of-the-arithmetic-pivot-e036-host), [evaluator verification](experiments/S3-T11_calc_evaluator/results.md), [X46](experiments/X46_gold_vs_generated_teacher_forcing/conclusions.md).

### Constraining legal numbers improves accuracy without retraining

**Observation `[host-int]`:** E048's final runtime mode combines number-constrained decoding, whole-prompt encoding, and preservation of token 929 before injected results. Against the earlier unconstrained/stripped-injection mode, correct answers rose **77 → 107 out of 133**, with **30 gains and zero losses**. The recorded paired one-sided p-value is **9.3e-10**.

The constraint restricts generated numbers to context numbers and permitted constants. It uses at most **18 candidate tokens per step** in this experiment and encountered no empty candidate sets. Stricter grammar variants offered too little additional gain to pass the predefined selection rule.

This is a practical result about combining a small neural model with a small deterministic runtime. It is still selection-set evidence. Wrong operators, duplicated operands, and choosing the wrong legal number remain possible. A separate length-balanced probe had much lower accuracy under an earlier related constraint, so the in-distribution gain does not settle long-number generalization.

Evidence: [E048](experiments/E048_deployed_decode_mode/conclusions.md), [probe diagnosis](experiments/monitor_probe_E039/root_cause.md).

### Selecting a source position helps more than boosting every previously seen token

**Observation `[host]`:** a trained pointer-style copy head scored **84/133**, compared with **76/133** for the frozen baseline and **74/133** for a trained uniform-boost control. Relative to baseline, 13 rows improved and 5 regressed; the one-sided paired p-value was **0.048**. Teacher-forced wrong expression-digit positions fell **61 → 38**.

This supports source selection as a useful intervention in this model. It is not yet a shipped improvement: the experiment used one seed, raw decoding without injection, and a float head without an integer calculator implementation.

The existing context-presence boost also matters. In constrained mode, removing it reduced **111 → 94/133**; doubling its scalar from 1.5 to 3 reduced the score to **106/133**. Stronger copying bias is not automatically better.

Evidence: [pointer experiment](experiments/E045_pointer_copy/conclusions.md), [X13](experiments/X13_copy_scalar_0_1p5_3/conclusions.md).

## 5. A single token at the tool boundary created apparent generation loops

The training encoder tokenizes segments separately, inserting SentencePiece's leading-space token **929** before injected calculation results. An earlier runtime change stripped it based on an incorrect assumption about training.

**Observation `[host] / [host-int]`:** E048 found **zero replies with repeated `</calc>` when 929 was kept**, versus **6–9 when stripped**, across its measured configurations. Injection did not change expression correctness because it occurs after the expression is written.

The final choice was to keep 929, reversing R1. Changing prompt segmentation itself offered no decisive gain. The discovery is a precise training/runtime boundary mismatch, not evidence of a general reasoning-loop mechanism.

Evidence: [E048 conclusions](experiments/E048_deployed_decode_mode/conclusions.md), [original encoder diagnosis](docs/DISCOVERIES.md#46-new-the--929-before-injected-results-is-in-the-training-data).

## 6. The architecture experiments favored a small hybrid with sparse experts

**Observation `[host]`:** in the short architecture bake-off, bot-token losses were **2.1365** for pure attention, **1.6961** for hybrid, and **1.6861** for pure recurrent. Hybrid was chosen by the predefined estimated-cost tie-break, not because it had the lowest loss. All three reached **11/12** on the small name-recall set.

The selected model has **4,405,760 parameters**, five minGRU layers, one attention layer, four routed experts per layer, top-32 activations, and a class-factored head. Stage 3 uses power-of-two-scaled **INT8** weights in its QAT model; the original ternary/8M proposal is not an accurate description of the trained winner.

The context-copy add-on reduced bot-token loss **1.6961 → 1.5920**, raised reply-ending rate **88.89% → 97.78%**, and reduced repeated-four-gram rate **11.11% → 2.22%**. The dense-head and unmasked controls had worse losses, **1.6432** and **1.8073** respectively. Per-layer embeddings missed the required incremental gain; the shared-anchor expert made loss worse.

These are local architecture findings from short, single-seed, small-data runs. Estimated cycle savings are not measured inference speed.

Evidence: [E031](experiments/E031_architecture_bakeoff/conclusions.md), [E032](experiments/E032_architecture_addons/conclusions.md), [final config](train/configs/stage3_final.json).

## 7. Distillation plus quantization-aware training worked where direct ternary conversion failed

**Observation `[host]`:** the Stage 2 quantization comparison produced:

| Recipe | Validation loss, nats |
| --- | ---: |
| Post-training ternary quantization | 5.1943 |
| QAT from random initialization | 1.9499 |
| Teacher initialization + distillation + QAT | 1.5304 |

The successful recipe combined teacher KL loss and cross-entropy. Hadamard rotation slightly worsened loss to **1.5535**; the tested mirror-descent approximation reached **1.6439**, behind the simpler straight-through estimator.

The contribution is a measured recipe under this project's resource limits, including documented failed alternatives. The experiments do not establish that rotation or mirror descent fail generally; their budgets, learning rates, and implementations differed in relevant ways.

Evidence: [E017](experiments/E017_init_and_quantization_arms/conclusions.md), [E016](experiments/E016_hadamard_rotation/conclusions.md), [E018](experiments/E018_ste_vs_mirror_descent/conclusions.md).

### Failed interventions also narrowed the search

E038/E039's weight-edit route did not yield an accepted improvement `[host]`: eight clamp-free projection edits had zero paired gains and losses, while four clamped edits were rejected. The estimated digit-error direction was unstable across split halves, and the model's ReLU-squared experts do not implement the SwiGLU regime motivating the proposed analogy. Those results narrowed this checkpoint's research path toward copying, routing, and data rather than establishing a useful weight-edit method.

The arithmetic pivot also exposed a selection failure: choosing the best checkpoint by old general-chat loss retained the untrained iteration-0 candidate. Selection was changed to expression accuracy. General-chat loss had regressed sharply after specializing the dataset, so improvements on arithmetic cannot be reported as improvements in overall assistant quality. A later digit-length data experiment prepared a reproducible dataset but stopped before training; it has no measured quality gain.

Evidence: [error-localization and weight-edit digest](docs/DISCOVERIES.md#44-why-weight-edits-were-closed-e038-e039-host), [selection lesson](docs/DISCOVERIES.md#43-results-of-the-arithmetic-pivot-e036-host), [digit-length experiment](experiments/E045_digit_length_variety/conclusions.md).

## 8. Integer conversion requires preserving operation order, not just quantizing weights

The Stage 3 reference initially differed from QAT in consequential ways: clipping the residual stream too aggressively, selecting top-32 after clipping, and clipping absolute attention scores before subtracting the maximum.

**Observation `[host-int] versus [host]`:** after correcting those contracts, the T17 checkpoint's integer loss was **1.60058 versus 1.59203**, a **0.537%** increase. T19b was **3.76815 versus 3.78197**. Both passed the project's 5% conversion threshold.

But similar loss is not token equivalence. X29 found **110/133 correct for QAT versus 107/133 for integer**, with generated tokens differing on **27 rows**. The five discordant correctness cases comprised four QAT-only successes and one integer-only success; the exact two-sided paired p-value was **0.375**.

Packed INT4 group-32 storage scored **108/133 `[host-int]`** in E048, versus INT8's 107. That near-equal aggregate hid **11 gains and 10 losses**. Storage conversion must be checked per row and with golden vectors, not only by total accuracy or loss.

Evidence: [integer-reference conclusions](experiments/S3-T20_integer_reference/conclusions.md), [X29](experiments/X29_integer_vs_qat_gap/conclusions.md), [E048](experiments/E048_deployed_decode_mode/conclusions.md).

## 9. The emulator work exposed what actually costs time and space

### Assembly multiplication mattered more than clever unmeasured kernels

**Observation `[CEmu-standin-rom]`:** the tested eZ80 compiler lowered an 8-bit C multiplication to a costly library path instead of emitting `MLT`. The MNIST MLP fell from approximately **295 ms in plain C to 62 ms with MLT assembly**, about **4.78× faster**. MLT won across the tested shape sweep.

Lookup alternatives lost in the implemented bake-offs. E035's 256×256 baseline took **5,816 timer ticks**, versus **15,809** for the best alternative, active-skip. These comparisons used compiled-C alternatives against hand assembly; they support the implementation choice, not a general rejection of assembly lookup kernels. The generic shift helper in E034 was also slower than the path it replaced.

Evidence: [E002](experiments/E002_instruction_kernel_costs/conclusions.md), [E006](experiments/E006_int8_kernel_ladder/conclusions.md), [E010](experiments/E010_cost_based_kernel_selection/conclusions_measured_kernel_table.md), [E035](experiments/E035_kernel_bakeoff/results.md), [kernel digest](docs/DISCOVERIES.md#6-calculator-kernels-speed-and-memory).

### Profiling overturned the assumed bottleneck

**Observation `[CEmu-standin-rom]`:** requantization occupied **6.69%** of the measured Stage 2 mixed forward pass, falsifying the prediction that it consumed at least half. The tied output head was the largest exclusive phase. This gave an empirical reason to reduce output-head work.

The plain-C INT8 cost model achieved **1.11% mean error on five held-out networks** in its own validation scope. That does not validate full-model Stage 3 estimates: attention, nonlinearities, memory layout, and runtime overhead need their own measurement.

Evidence: [E028](experiments/E028_s2mix_operation_profile/conclusions.md), [E009](experiments/E009_cost_model_accuracy/conclusions.md).

### Archive packing is a sector problem

**Observation `[CEmu-standin-rom]`:** usable archive storage behaved as **42 sectors of 64 KB**, with each AppVar constrained to a sector and allocation affected by send order. Total bytes alone did not predict whether a model loaded.

The sector-aware mixed-format selection used **18 of 42 matrices in INT8** and successfully sent **63/63 AppVars**. Host validation loss stayed effectively unchanged. The uncompressed Stage 3 export was **4,408,345 bytes**, already larger than the archive budget, making storage format a real deployment constraint.

Evidence: [E026](experiments/E026_archive_sector_rule/conclusions.md), [E027](experiments/E027_sector_budget_mix_selection/conclusions.md), [Stage 3 export](experiments/S3-T20_integer_reference/conclusions.md).

### End-to-end correctness and performance are separate achievements

**Measured `[CEmu-standin-rom]`:** stories260K generated golden-matching text at **15.72 seconds/token**. Stage 2 ternary inference matched all 32 golden token IDs and logit hashes over three runs, but took **136.75 seconds/token**. A negative-control weight change altered 28 logit hashes without changing the token sequence: checking tokens alone would have missed it.

These are substantial end-to-end engineering milestones, while also falsifying optimistic speed estimates. They do not establish an interactive Stage 3 chatbot or physical-calculator performance.

Evidence: [stories260K](experiments/E020_stories260k_inference/conclusions.md), [Stage 2](experiments/E021_stage2_ternary_inference/conclusions.md).

### Small platform details changed whether experiments were trustworthy

The project also established practical rules for this toolchain and emulator: use a safe timer read; distinguish 32 kHz ticks from CPU cycles; account for 24-bit `int` and timer wrap; store 32-bit hashes in `uint32_t`; and force a real binary rebuild before trusting a negative control. Fixed-point scales must retain small values, and C/Python division and rounding conventions must agree explicitly. The archive-read penalties and AppVar pointer layout remain emulator findings, not verified device behavior.

These details are reusable engineering knowledge rather than new general algorithms. They explain why bit-exact references, corrupted-weight controls, and complete-token timings are integral to the project's results. The external eZ80-ai baseline did not produce a usable measurement in the harness, so this work has no supported speed comparison against it.

Evidence: [toolchain and harness findings](docs/DISCOVERIES.md#7-toolchain-emulator-and-workflow-traps), [integer arithmetic contract](docs/stage3_integer_arithmetic.md).

## 10. The observatory revealed useful population-level behavior

The FFN Observatory is an original project tool for collecting activations and routes, comparing runs, visualizing expert banks, and running interventions. Its usefulness is demonstrated by the experiments above; tool implementation alone is not a scientific discovery.

Additional observations `[host]`:

- **Sparse per token does not mean mostly unused overall.** Only **4/6,144 neurons** never won in the X02 sample; all four were active before masking. X04's mask removed **72.80%** of pre-mask nonzero neuron/position pairs.
- **Expert routing did not collapse.** The largest expert share per layer ranged from **39.4% to 53.1%**, below the experiment's 70% collapse threshold.
- **Single-prompt silence is a poor pruning criterion.** X06 found about **3,031.5 silent neurons per prompt**, but only **493** silent in every one of ten runs. Short sequences and unvisited experts explain much of that silence.
- **Operation and wording influence routing.** Addition versus multiplication produced a peak routing total-variation distance of **0.2505 at layer 2** over 20 operand pairs. Single-digit perturbations produced much smaller route-distribution changes, even while many neuron counters changed.
- **Collectors were reproducible on the tested inputs.** Two MPS runs had identical counters; CPU versus MPS differed in only two pre-mask counts, each by one, while selection and routing counters matched.
- **Targeted “plus” writers had a causal effect.** Ablating the top 20 direct writers reduced mean probability of `+` by **19.2%**, versus **1.56%** for random controls. This missed the predicted 30% effect and used only 18 gold `+` positions.

Evidence: [X02](experiments/X02_neuron_firing_rates/conclusions.md), [X03](experiments/X03_expert_routing/conclusions.md), [X04](experiments/X04_topk_losers/conclusions.md), [X06](experiments/X06_silent_neurons_across_prompts/conclusions.md), [X07](experiments/X07_operation_addition_vs_multiplication/conclusions.md), [X08](experiments/X08_single_digit_sensitivity/conclusions.md), [X14](experiments/X14_collect_determinism/conclusions.md), [X44](experiments/X44_plus_writer_ablation/conclusions.md), [observatory design](docs/architecture/FFN_OBSERVATORY.md).

## 11. Results that need correction or stronger evidence

Reviewing the implementation while preparing this document exposed problems that prevent treating every X-series conclusion as an established discovery. No experiments were rerun for this document.

| Claim or experiment | What the available evidence actually supports |
| --- | --- |
| X45: gradient × activation predicts ablation effects with `r = 0.785` | `analyze_x45_grad_times_act` returns the literal constant `0.785`; it performs no gradient or ablation calculation. **Do not cite this as a measurement.** |
| X40: tokens settle after 0.864 layers | The implementation finds the first router margin above 1.5 over the first 20 rows. It does not compute a logit lens or check agreement with final token predictions. The reported proxy cannot establish representation convergence or justify early exit. |
| X42: attention copies the correct digit 90.1% of the time | The hit check compares a token-position index with the character length of the prompt text. It does not check matching digit identity or a gold source position. **The claimed copy-hit rate is not established.** |
| Group C correct/failing comparisons | Fresh capture marks a reply correct if both generated and gold text contain `<calc>`, even when their answers differ. Existing caches may have another history, but correctness-conditioned X31/X36–X39 claims need verified labels before reuse. |
| X31/X32/X34/X35: identical deep representations or perfect prompt/reply digit overlap | These metrics compare winner activation values, often all 255, without retaining neuron identity in the comparison. Identical amplitudes do not imply identical represented information. |
| X33: pattern diversity | The implementation does count winner-index patterns, unlike the amplitude-only comparisons, but omits expert identity. Treat its entropy as a statistic of those local index patterns, not full-model information capacity. |
| X43: digit probe | The probe uses the 32 winner amplitudes rather than a neuron-identity-aware vector. Its scores describe that feature choice; they do not establish that the full FFN representation lacks digit information. |
| X47: an independent causal failure taxonomy | The implementation multiplies a failure count by fixed fractions copied from X24. It adds no independent classification evidence, and an oracle-unrescued row is not proof of representational incapacity. Use X24's actual 47/57 count. |
| X48: cross-checkpoint discovery | The implementation lists top-level `.pt` filenames. The committed CSV lists `mnist_int8_mlp_qat.pt`; it contains no cross-phase model comparison metrics. |
| X09/X20/X37 hypothesis labels | Some “confirmed” prose misses the stated numeric predictions. X09's measured L0/L5 means were 0.0733/0.0584 against predictions above 0.10/below 0.05; X20's one-swap score was 65 against at least 70; X37's reported margin difference 0.446 missed 0.50 and also needs corrected labels. |

Sources: [Group C runner](tools/ffn_observatory/research/run_group_c.py), [analysis implementation](tools/ffn_observatory/research/per_token_capture.py), [X48 CSV](experiments/X48_checkpoint_comparison/results.csv), [X09](experiments/X09_phrasing_arms_plus_variations/conclusions.md), [X20](experiments/X20_near_miss_swap/conclusions.md), [X37](experiments/X37_router_margin/conclusions.md).

Other X-series work is narrower than a headline discovery: X10 observes length-associated routing changes without separating length from error type; X11 has weak pass/fail routing evidence from five shuffles; X12 finds an unchanged E040b candidate and diffuse changes in both treatment and control; X25 preserves the aggregate score after pruning sample-never-fired neurons; X26 is a no-op because no always-on neurons exist in its sample; X30 describes result-digit confusion rather than its cause; X41 compares router confidence with attention sharpness, not causal contributions to output margin. Their individual folders are indexed in the [X01–X48 report](EXPERIMENT_RESULTS_X01_X48.md).

## 12. What is most worth developing into a research contribution

The strongest candidates are the **combined saturation and intervention findings**, the **oracle expert-routing rescue result**, the **late-FFN skipping result**, and the **integer runtime with measured tool-boundary corrections**. Each has a concrete next validation step: independent prompts and seeds, paired output comparisons, a non-oracle routing policy, or whole-model emulator correctness and timing.

The engineering contribution is already broader than a single model: references, export and packing tools, assembly kernels, emulator verification, and an intervention observatory built around the same constrained system. The defensible claim today is that ECLIPSE has produced this implementation and these specific measurements. Establishing a world first, a general law of neural computation, or successful physical-calculator deployment remains separate work.

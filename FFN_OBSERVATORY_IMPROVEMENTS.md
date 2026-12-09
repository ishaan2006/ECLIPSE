# FFN Observatory: Future Improvements Roadmap

This document covers all proposed improvements for the **FFN Observatory** GUI, visualization engine, mechanistic interpretability tools, and observatory-driven model surgery.

> **Note on Numbers:** Existing repository measurements are labeled with their verification domain (`[host]`, `[host-int]`, `[CEmu-standin-rom]`). All projected speedups and capacity gains for unbuilt features below are **unmeasured engineering estimates**.

---

## 1. Interactive Visualization & Playback Upgrades (`#/explore` & `#/prompt-lab`)

### 1.1 Observe Generated Reply Tokens in Explore Playback
- **Current State:** `tools/observe_prompt.py` collects FFN activations over the input prompt tokens (`0..N-1`) and displays the generated chat response in the **Model Response** card (`tools/ffn_observatory/viewer/pages/prompt_lab.js`).
- **Improvement:** Append `reply.generated_token_ids` to the observed sequence during `collect` and mark the prompt/reply boundary in the `#/explore` Token Playback scrubber.
- **Benefit:** Users can scrub step-by-step not just through their input prompt, but through the model's generated reply—watching expert routing shift at the exact token `<calc>` opens, digits are copied, and `</calc>` closes.

### 1.2 Side-by-Side 3D/2D Activation Diff Mode ($\Delta$ Heatmap)
- **Current State:** `#/explore` renders one run at a time, while `runs.compare` operates as a separate tabular action.
- **Improvement:** Add a **"Compare Against Run"** selector directly in `#/explore` that colors the 3D bars and 2D heatmap by activation difference ($\Delta = \text{Run A} - \text{Run B}$).
- **Benefit:** Comparing minimal contrast prompts such as `"what is 13 plus 29"` vs `"what is 13 times 29"` visually isolates the exact expert banks and neurons responsible for addition vs multiplication in a single view.

### 1.3 Copy-Head Pointer Attribution Overlay in Prompt Lab
- **Foundation:** The Stage 3 architecture uses `copy_operator_scalar` (`tools/ffn_observatory/research/student_copy_weights.py` and `student_attention_capture.py`) to copy numbers from the user's prompt into `<calc>...</calc>`.
- **Improvement:** In the Prompt Lab **Model Response** card, hovering over any digit or number inside `<calc>(1-12)*1</calc>` highlights the source prompt token chip above that contributed the highest copy-head attention score.
- **Benefit:** Makes it immediately clear which prompt tokens caused the model to emit specific operands inside `<calc>`.

---

## 2. Interactive Causal Interventions & Model Surgery in the GUI

### 2.1 Interactive Neuron Clamping & Ablation Controls in `#/explore`
- **Current State:** `#/explore` is a read-only inspector of recorded activations in `stats.sqlite`.
- **Improvement:** Allow users to click any neuron bar in the 3D Explorer or row in the data table (e.g., `layer:5/routed:1 #166`) and add it to an active **Intervention List**:
  - **Ablate (`= 0`):** Force the neuron off during forward passes.
  - **Clamp (`= k`):** Lock the neuron to a fixed activation value.
  - **Scale (`× factor`):** Amplify or dampen the neuron's output.
- **Benefit:** Users can immediately re-run a prompt in Prompt Lab with those interventions active and watch how the generated text, expert routing, and `<calc>` expressions change—turning the Observatory from a passive viewer into a causal testing lab.

### 2.2 Closed-Loop "Click-to-Patch" Weight Surgery in the GUI
- **Foundation:** Built on the rank-1 integer column edit work in `tests/test_stage3_e039_integer_edit.py`, `tools/ffn_observatory/research/e039_run.py`, and `tools/ffn_observatory/research/logit_attribution.py`.
- **Improvement:** Add a guided workflow in the GUI that:
  1. Takes a failing prompt from Prompt Lab and the user's desired target token (e.g., `+` instead of `*`, or `/` instead of `*`).
  2. Runs **Logit Attribution** to locate the specific expert `down_proj` column pushing the wrong operator logit.
  3. Computes a surgical rank-1 integer weight nudge to suppress the erroneous logit.
  4. Automatically runs the 133-row selection benchmark in the background to verify zero regressions (`[host-int]`), and exports the patched checkpoint.

---

## 3. Automated Interpretability & Model Optimization via Observatory Data

### 3.1 Automated Semantic Neuron Atlas (Auto-Labeling All 6,144 Neurons)
- **Current State:** Neurons are displayed by structural coordinates (`layer:5/routed:1 #166`).
- **Foundation:** Combine corpus top-activating token contexts with `tools/ffn_observatory/research/dream_generator.py`.
- **Improvement:** Run an offline indexing pass across the corpus that records the top-activating n-grams for each of the $6 \times 4 \times 256 = 6,144$ FFN neurons and assigns a concise 2–3 word semantic badge (e.g., `#166: "Math Span Closer"`, `#54: "Digit Copy Gate"`, `#197: "Unit Conversion Noun"`).
- **Benefit:** Hovering any bar in the 3D Explorer or reading the Top Active Neurons table immediately tells you *what human concept* that neuron detects.

### 3.2 Observatory-Driven Dead-Neuron Pruning & Capacity Reallocation
- **Current State:** The Observatory already records `activation_count == 0` (dead neurons), `quantization_zero_count`, and co-activation statistics in `stats.sqlite`.
- **Improvement:** Use full-corpus Observatory runs to identify neurons that never fire across the entire dataset (or neuron pairs with near-1.0 activation correlation):
  1. **Inference Compaction:** Strip dead columns out of the packed int8/int4 expert weight matrices so the calculator skips dead weights entirely.
  2. **QAT Re-initialization:** Re-initialize dead neurons during QAT fine-tuning so 100% of the 256 neurons per bank contribute useful capacity.

### 3.3 Logit-Lens Threshold Calibration for Early-Exit Inference
- **Foundation:** `tools/ffn_observatory/research/logit_lens.py` projects intermediate layer residuals through the output head to see when the model's top-1 prediction stabilizes.
- **Improvement:** Add an Observatory analysis view that measures per-layer top-1 agreement with Layer 5 across a run, automatically computing optimal integer logit-margin thresholds so the calculator runtime can skip Layers 4–5 on trivial suffix tokens (`</calc>`, `.`, `<end>`).

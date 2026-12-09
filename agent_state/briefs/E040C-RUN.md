# E040C-RUN (plan section 4 E040c; section 2 sources 13, 14, 07)
Goal: on-policy GKD: sample the student's own replies on training prompts (shipped mode), teacher scores them (reverse KL), reward = 1 - Levenshtein(student expr, gold)/max len, random-expert dreaming p=0.1, lambda in {0.3} (0.6 only if 0.3 inconclusive). Start from the best of E040a/E040b (the combination is decided later; this arm alone from the same base checkpoint as E040a/b).
Tools: F76 rollout viewer, F78 rollout diversity, F77 on/off-policy mix meter (branch s3-e040-e041b-tools).
Teacher forward passes allowed; no teacher training. Keep rule as before. Acceptance: experiments/E040c/ results and verdict; make -C tests fast passes. needs_gpu=1.

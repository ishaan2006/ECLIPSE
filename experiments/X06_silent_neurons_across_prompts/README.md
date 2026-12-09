# X06 silent neurons across prompts

Question: is neuron silence fixed (prunable) or prompt-dependent? Status: ran.

Commands (from worktree root, `build` symlinked to the shared build dir):

    PYTHONPATH=$PWD /Users/ishaandixit/TIG1/.venv/bin/python experiments/X06_silent_neurons_across_prompts/run.py

Outputs: `summary.json` (committed); collect runs and CSVs under `build/x06/` (ignored). Decode rule: shipped,
unconstrained greedy, ste style, one user turn. Silent = at least one opportunity and zero activations in that run.
Helpers: `tools/ffn_observatory/research/swarm_x_common.py` (tests: `tests/test_swarm_x_common.py`).

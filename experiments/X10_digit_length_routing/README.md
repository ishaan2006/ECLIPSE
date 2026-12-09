# X10 digit length vs routing and saturation

Question: does expert routing or saturation shift with number length (1 to 5 digits)? Status: ran.

    PYTHONPATH=$PWD /Users/ishaandixit/TIG1/.venv/bin/python experiments/X10_digit_length_routing/run.py

Prompts "A + B" with equal-length numbers, seed 20261114, 20 per length, ste style, shipped unconstrained greedy.
Outputs: `summary.json`; collect runs under `build/x10/` (ignored).

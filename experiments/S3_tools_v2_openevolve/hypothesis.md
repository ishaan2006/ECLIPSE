# Hypothesis: OpenEvolve 6-Iteration Optimization of `reference/stage3_tools_v2.py`

- **Claim:** Evolving `reference/stage3_tools_v2.py` over 6 iterations (Horner + Newton-Raphson polynomial root finding, general rational LCD clearing, general radical/abs linear isolation, linear-combination elementary calculus for `diff`/`int`, direct pre-dispatch without v1 exception fallback, and precompiled regex/matrix fast paths) will increase extended benchmark accuracy from `<65%` to `100.0%` (`65/65` cases across Tiers 1–3) while reducing total execution time across the 65-case suite by at least `3.0x` (`[host]`).
- **Falsification threshold:** Falsified if accuracy on the 65-case Tier 1–3 suite is `<98%` or speedup over `initial_program.py` is `<2.0x`.

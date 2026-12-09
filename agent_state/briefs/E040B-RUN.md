# E040B-RUN (plan section 4 E040b; plan appendix A pseudocode)
CORRECTION (orchestrator): a previous attempt blocked itself saying the E039 verdict was unresolved. That was wrong. The verdict is committed at experiments/E039_drift_guard/verdict.md ("E039 verdict: keep"), and the incumbent is E039 constrained shipped mode. Do not block on it; read that file and use that mode.
Goal: one arm: token weights from aTTT n-gram damping w = max(floor, 1/(1+f)), n=3, floor in {0.2} (floor 0.05 only if 0.2 inconclusive), plus the TTT-Discover per-bucket softmax weights with KL budget ln 2 (only as separate arm if time).
Setup: from incumbent, 300 iterations at 0.25x E036 LR, shifts frozen, selection every 50 iterations on 133 rows, shipped mode. Keep if b - c >= 5, p < 0.1, drift guard and overfit monitor pass.
Tools: O74 token weight inspector, O75 bucket weight calculator (on branch from s3-e040-e041b-tools).
Acceptance: results.csv, summary.md, verdict.md in experiments/E040b/; make -C tests fast passes.
needs_gpu=1.

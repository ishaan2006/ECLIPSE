# Common rules for every swarm worker

You are a worker in the Stage 3 swarm. Read this file and your task brief (agent_state/briefs/<ID>.md) in full before you start.

Setup (do first, once):
- Your worktree is the repo. Environment dirs are git-ignored and missing in new worktrees. Symlink them from the main checkout and add them to your local exclude file, never commit them:
  for d in .venv third_party build datasets models CEdev; do [ -e /Users/ishaandixit/TIG1/$d ] && [ ! -e $d ] && ln -s /Users/ishaandixit/TIG1/$d $d; done
  EX=$(git rev-parse --git-path info/exclude); printf '.venv\nthird_party\nbuild\ndatasets\nmodels\nCEdev\n' >> "$EX"
- Python: use .venv/bin/python and .venv/bin/pytest. Full gate: make -C tests fast (must pass before you report done).

Hard rules:
- The plan is docs/STAGE3_UNIFIED_PLAN.md. It is the authority.
- Never ask questions. Where a choice is ambiguous, pick the option most consistent with the plan, append the decision and reason to agent_state/DECISIONS_AGENT.md (append only, never delete lines), and keep going. Never edit DECISIONS.md (human file).
- Commit on your own branch only. Every commit: git -c user.name="Ishaan Dixit" -c user.email="62216777+ishaan2006@users.noreply.github.com" commit. No Co-Authored-By, Claude-Session or "Generated with" lines.
- Never commit weights, checkpoints, build/, datasets/, models/ or third_party/. Never force-push, rebase, reset shared history, or delete experiment results.
- Probe split (F51, read only through the F52 monitor guard) is read-only for selection. Monitors and E047 only.
- The 150-row eval: read it ONLY when the lockout ledger (O47) allows it for a final candidate. Log every read in the ledger. Never read it for selection.
- One change per experiment. Commit hypothesis.md (final, DRAFT marker removed) before any run. Label ideas [paper], [mine] or [v2].
- GPU: at most 2 training jobs on MPS at once. Items marked needs_gpu count toward this.
- Label every number [host], [host-int] or [ESTIMATE]. Never invent a number.
- A tool that fails its acceptance test is never used for a decision.

Finishing (the swarm continues automatically; do all steps):
1. Commit your work on your branch. Run make -C tests fast. Fix failures you caused.
2. Mark your item "done" (or "blocked" with a reason) in agent_state/WORK_QUEUE.json and commit.
3. Successor: read agent_state/WORK_QUEUE.json. Pick the first item with status "ready" whose deps are all "done", and whose needs_gpu count is below 2. If one exists:
   - mark it "claimed" with your worker name, and commit that queue change;
   - spawn it: orca worktree create --name <its worktree_name> --no-parent --base-branch stage3-orchestrate-agent-swarm --agent <its agent> --prompt "$(cat agent_state/briefs/COMMON.md) ... Read agent_state/briefs/<its id>.md and work it." (use the exact prompt text: tell the new worker to read COMMON.md and its brief file; do not paste the full brief).
   If no item is ready, write "QUEUE_IDLE: <reason>" in agent_state/SWARM.md and stop.
4. If you cannot finish your task, still do step 3 so the chain continues, and mark your item "blocked" with the reason.
5. Report: "done" with your commit hash, the make -C tests fast result, and the successor you spawned (or none).

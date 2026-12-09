"""Dispatch first parallel wave of Orca supervised workers for Category 1 & 2 campaign."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

CAMPAIGN_ID = "cat12_20261114_110715_1d28eb43"
RUN_ID = "run_943dfcebad6c"

def dispatch_worker(task_id: str, agent: str = "antigravity", worktree: str = "current") -> dict:
    cmd = [
        "orca", "orchestration", "worker-start",
        "--task", task_id,
        "--worktree", worktree,
        "--agent", agent,
        "--json",
    ]
    print(f"Starting worker for task {task_id} with agent {agent}...")
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    print(f"Dispatched worker: {data['result']}")
    return data["result"]

def main() -> None:
    tasks_path = Path("experiments/category12") / CAMPAIGN_ID / "orca_tasks.json"
    task_ids = json.loads(tasks_path.read_text(encoding="utf-8"))

    # First wave tasks: Lane A, Lane I, Lane D, Lane B, Lane C, Reviewer
    wave1_lanes = ["lane_a", "lane_i", "lane_d", "lane_b", "lane_c", "reviewer"]
    dispatches = {}

    for lane in wave1_lanes:
        tid = task_ids[lane]
        try:
            disp = dispatch_worker(tid, agent="antigravity", worktree="current")
            dispatches[lane] = disp
        except (subprocess.CalledProcessError, KeyError, RuntimeError) as e:
            print(f"Failed to dispatch {lane} ({tid}): {e}")

    dispatches_path = Path("experiments/category12") / CAMPAIGN_ID / "wave1_dispatches.json"
    dispatches_path.write_text(json.dumps(dispatches, indent=2), encoding="utf-8")
    print(f"Wave 1 dispatches saved to {dispatches_path}")

if __name__ == "__main__":
    main()

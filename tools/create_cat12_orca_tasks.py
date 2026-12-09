"""Create Orca Tasks for Category 1 & 2 campaign."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

CAMPAIGN_ID = "cat12_20261114_110715_1d28eb43"
RUN_ID = "run_943dfcebad6c"

def create_task(title: str, spec: str, deps: list[str] | None = None) -> str:
    cmd = [
        "orca", "orchestration", "task-create",
        "--task-title", title,
        "--spec", spec,
        "--run", RUN_ID,
        "--json",
    ]
    if deps:
        cmd.extend(["--deps", json.dumps(deps)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    task_id = data["result"]["taskId"]
    print(f"Created task {task_id}: {title}")
    return task_id

def main() -> None:
    task_ids = {}

    # 1. Platform Owner Task
    spec_platform = f"""You are the Orca Platform Owner worker for ECLIPSE category 1–2 execution.
Campaign: {CAMPAIGN_ID}. Run: {RUN_ID}.
Goal: Verify baseline reproduction (E048 deployed-decode mode), maintain resource queue locks, provide immutable dataset/scoring helpers, and aggregate results.
Allowed code paths: tools/category12_resource_queue.py, tools/generate_cat12_manifest.py, build/category12/{CAMPAIGN_ID}/, experiments/category12/{CAMPAIGN_ID}/.
Evidence: E048 reproduction bit-exact parity, queue lock verification, assets_manifest.json.
Follow Orca worker_done protocol on completion."""
    task_ids["platform"] = create_task("Platform Owner: Base Assets, Queue & Aggregation", spec_platform)

    # 2. Independent Reviewer Task
    spec_reviewer = f"""You are the Independent Reviewer for ECLIPSE category 1–2 execution.
Campaign: {CAMPAIGN_ID}. Run: {RUN_ID}.
Goal: Audit scorer validity, check for data leakage, verify integer arithmetic byte-for-byte, inspect timing setup, audit resource accounting, and ensure reported runs actually happened.
Allowed code paths: Read-only access to all lanes; produce audit reports in experiments/category12/{CAMPAIGN_ID}/audits/.
Follow Orca worker_done protocol."""
    task_ids["reviewer"] = create_task("Independent Reviewer: Scorer, Leakage & Artifact Audit", spec_reviewer, [task_ids["platform"]])

    # 3. Lane A Task
    spec_lane_a = f"""You are the Orca supervised worker for Lane A: Input/generalization discovery.
Campaign: {CAMPAIGN_ID}. Assigned IDs: D002, D003, D004, D014, D017, D019.
Goal: Implement paired number/notation/wording probes, constraint reachability audit, token cost distribution, and owner-task portfolio.
Required Domains: [H/I; ADAPT/NEW]. No retraining needed for initial baseline tests.
Outputs: experiments/category12/{CAMPAIGN_ID}/configs/, summaries/, build/category12/{CAMPAIGN_ID}/runs/.
Follow Orca worker_done protocol."""
    task_ids["lane_a"] = create_task("Lane A: Input/Generalization Discovery (D002, D003, D004, D014, D017, D019)", spec_lane_a, [task_ids["platform"]])

    # 4. Lane B Task
    spec_lane_b = f"""You are the Orca supervised worker for Lane B: Integer state/search/cache discovery.
Campaign: {CAMPAIGN_ID}. Assigned IDs: D005, D006, D007, D015, D016.
Goal: Run long-session endurance (10/50/200 turns), trace-driven cache simulation (0/2/4/8/16/32 KiB), precision allocation by component, candidate program search vs verification cost, and fixed-point resolution horizon.
Required Domains: [H/I, I/C]. Separate simulation from CEmu work. Use resource queue for CEmu benchmarking.
Outputs: build/category12/{CAMPAIGN_ID}/runs/, experiments/category12/{CAMPAIGN_ID}/summaries/.
Follow Orca worker_done protocol."""
    task_ids["lane_b"] = create_task("Lane B: Integer State, Search & Cache Discovery (D005, D006, D007, D015, D016)", spec_lane_b, [task_ids["platform"]])

    # 5. Lane C Task
    spec_lane_c = f"""You are the Orca supervised worker for Lane C: Capacity and architecture.
Campaign: {CAMPAIGN_ID}. Assigned IDs: D001, D009, D018, T007, T008, T009, T019.
Goal: Establish width/depth and expert-count configs, data x capacity learning surfaces (50K-1M params), smallest task models, and train/test compute tradeoffs.
Supply screened candidate shapes to Lane G. Gate all heavy MPS training through tools.category12_resource_queue (mps_heavy).
Outputs: build/category12/{CAMPAIGN_ID}/runs/, experiments/category12/{CAMPAIGN_ID}/summaries/.
Follow Orca worker_done protocol."""
    task_ids["lane_c"] = create_task("Lane C: Capacity & Architecture (D001, D009, D018, T007, T008, T009, T019)", spec_lane_c, [task_ids["platform"]])

    # 6. Lane D Task
    spec_lane_d = f"""You are the Orca supervised worker for Lane D: Lightweight engines and knowledge.
Campaign: {CAMPAIGN_ID}. Assigned IDs: D011, D012, D013, T076, T077.
Goal: Test cheap-feature task predictability, representation lower bounds, knowledge placement crossover (weights vs compressed index vs hybrid), dictionary/cache, and small non-generative controllers.
Required Domains: [H, H/I].
Outputs: build/category12/{CAMPAIGN_ID}/runs/, experiments/category12/{CAMPAIGN_ID}/summaries/.
Follow Orca worker_done protocol."""
    task_ids["lane_d"] = create_task("Lane D: Lightweight Engines & Knowledge (D011, D012, D013, T076, T077)", spec_lane_d, [task_ids["platform"]])

    # 7. Lane E Task
    spec_lane_e = f"""You are the Orca supervised worker for Lane E: Weight storage and installation.
Campaign: {CAMPAIGN_ID}. Assigned IDs: T001, T003, T006, T070.
Goal: Precision allocation (packed INT4 vs 2/4/8-bit), high-precision exceptions and scaling formats, random-access lossless blocks (256B/1KiB/4KiB tiles), and sector-aware calculator packing.
Requires round-trip integer validation and CEmu install tests.
Outputs: build/category12/{CAMPAIGN_ID}/runs/, experiments/category12/{CAMPAIGN_ID}/summaries/.
Follow Orca worker_done protocol."""
    task_ids["lane_e"] = create_task("Lane E: Weight Storage & Installation (T001, T003, T006, T070)", spec_lane_e, [task_ids["platform"]])

    # 8. Lane F Task
    spec_lane_f = f"""You are the Orca supervised worker for Lane F: Tokenizer and attention.
Campaign: {CAMPAIGN_ID}. Assigned IDs: T025, T027, T061, T063.
Goal: Vocabulary and domain weighting (256/512/1024/2048 pieces), boundary and rare-name digit handling, KV bits and key widths (8/4/2-bit KV, 8/16/32/64 key width), position and sparse retrieval bias.
Outputs: build/category12/{CAMPAIGN_ID}/runs/, experiments/category12/{CAMPAIGN_ID}/summaries/.
Follow Orca worker_done protocol."""
    task_ids["lane_f"] = create_task("Lane F: Tokenizer & Attention (T025, T027, T061, T063)", spec_lane_f, [task_ids["platform"], task_ids["lane_a"]])

    # 9. Lane G Task
    spec_lane_g = f"""You are the Orca supervised worker for Lane G: Training objectives and distillation.
Campaign: {CAMPAIGN_ID}. Assigned IDs: T034, T035, T036, T038, T039, T040, T041, T042.
Goal: Logits vs sequence distillation, student-prefix correction, teacher diversity, action margin, quantization schedule, action/length weighting, outcome preference learning, disposable auxiliary heads.
Dependencies: Stable candidate shapes from Lane C. Gate heavy MPS training through resource queue.
Outputs: build/category12/{CAMPAIGN_ID}/runs/, experiments/category12/{CAMPAIGN_ID}/summaries/.
Follow Orca worker_done protocol."""
    task_ids["lane_g"] = create_task("Lane G: Training Objectives & Distillation (T034, T035, T036, T038, T039, T040, T041, T042)", spec_lane_g, [task_ids["lane_c"]])

    # 10. Lane H Task
    spec_lane_h = f"""You are the Orca supervised worker for Lane H: Training distribution.
Campaign: {CAMPAIGN_ID}. Assigned IDs: T043, T044, T045.
Goal: Coverage and extrapolation (curriculum vs factorial coverage), hard language and distractors (noise/negations), explanations, corrections, and replay fractions (0/25/50/75%).
Outputs: build/category12/{CAMPAIGN_ID}/runs/, experiments/category12/{CAMPAIGN_ID}/summaries/.
Follow Orca worker_done protocol."""
    task_ids["lane_h"] = create_task("Lane H: Training Distribution (T043, T044, T045)", spec_lane_h, [task_ids["platform"]])

    # 11. Lane I Task
    spec_lane_i = f"""You are the Orca supervised worker for Lane I: Numeric services.
Campaign: {CAMPAIGN_ID}. Assigned IDs: T046, T047, T048, T049, T050, T051.
Goal: Typed and nonlinear unit conversions, rational arithmetic with cross-cancellation, decimal fixed-point, small systems and bracketed roots, approximate functions/probabilities, interval arithmetic and stoichiometry.
Host references first, component CEmu ports next. Can advance while model training waits.
Outputs: build/category12/{CAMPAIGN_ID}/runs/, experiments/category12/{CAMPAIGN_ID}/summaries/.
Follow Orca worker_done protocol."""
    task_ids["lane_i"] = create_task("Lane I: Numeric Services (T046, T047, T048, T049, T050, T051)", spec_lane_i, [task_ids["platform"]])

    # 12. Lane J Task
    spec_lane_j = f"""You are the Orca supervised worker for Lane J: Termination and repetition.
Campaign: {CAMPAIGN_ID}. Assigned IDs: T059, T060.
Goal: Explicit finish head comparison vs end-token prediction, domain-aware repeat handling vs generic repetition penalties.
Outputs: build/category12/{CAMPAIGN_ID}/runs/, experiments/category12/{CAMPAIGN_ID}/summaries/.
Follow Orca worker_done protocol."""
    task_ids["lane_j"] = create_task("Lane J: Termination & Repetition (T059, T060)", spec_lane_j, [task_ids["platform"]])

    # 13. Lane K Task
    spec_lane_k = f"""You are the Orca supervised worker for Lane K: Nonlinearity tables.
Campaign: {CAMPAIGN_ID}. Assigned ID: T074.
Goal: Table footprint crossover (interpolated tables, direct flash tables, RAM tables), approximation errors, full-model quality, and CEmu cycle counts.
Coordinate with Lanes I and E.
Outputs: build/category12/{CAMPAIGN_ID}/runs/, experiments/category12/{CAMPAIGN_ID}/summaries/.
Follow Orca worker_done protocol."""
    task_ids["lane_k"] = create_task("Lane K: Nonlinearity Tables (T074)", spec_lane_k, [task_ids["platform"]])

    manifest_path = Path("experiments/category12") / CAMPAIGN_ID / "orca_tasks.json"
    manifest_path.write_text(json.dumps(task_ids, indent=2), encoding="utf-8")
    print("All tasks created and recorded in orca_tasks.json")

if __name__ == "__main__":
    main()

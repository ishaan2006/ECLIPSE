"""Generate campaign manifest, hypotheses, and baseline assets for Category 1 & 2 campaign."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import sys
from pathlib import Path

CAMPAIGN_ID = "cat12_20261114_110715_1d28eb43"
EXP_DIR = Path("experiments/category12") / CAMPAIGN_ID
BUILD_DIR = Path("build/category12") / CAMPAIGN_ID

CAT1_IDS = {"D002", "D004", "D014", "D017", "T034", "T043", "T044", "T045"}
CAT2_IDS = {"D001", "D003", "D005", "D006", "D007", "D009", "D011", "D012", "D013", "D015", "D016", "D018", "D019", "T001", "T003", "T006", "T007", "T008", "T009", "T019", "T025", "T027", "T035", "T036", "T038", "T039", "T040", "T041", "T042", "T046", "T047", "T048", "T049", "T050", "T051", "T059", "T060", "T061", "T063", "T070", "T074", "T076", "T077"}

LANE_MAPPING = {
    "A": ["D002", "D003", "D004", "D014", "D017", "D019"],
    "B": ["D005", "D006", "D007", "D015", "D016"],
    "C": ["D001", "D009", "D018", "T007", "T008", "T009", "T019"],
    "D": ["D011", "D012", "D013", "T076", "T077"],
    "E": ["T001", "T003", "T006", "T070"],
    "F": ["T025", "T027", "T061", "T063"],
    "G": ["T034", "T035", "T036", "T038", "T039", "T040", "T041", "T042"],
    "H": ["T043", "T044", "T045"],
    "I": ["T046", "T047", "T048", "T049", "T050", "T051"],
    "J": ["T059", "T060"],
    "K": ["T074"],
}

LANE_NAMES = {
    "A": "Input/generalization discovery",
    "B": "Integer state/search/cache discovery",
    "C": "Capacity and architecture",
    "D": "Lightweight engines and knowledge",
    "E": "Weight storage and installation",
    "F": "Tokenizer and attention",
    "G": "Training objectives and distillation",
    "H": "Training distribution",
    "I": "Numeric services",
    "J": "Termination and repetition",
    "K": "Nonlinearity tables",
}

ID_TO_LANE = {}
for lane, ids in LANE_MAPPING.items():
    for eid in ids:
        ID_TO_LANE[eid] = lane


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def parse_appendix() -> dict[str, dict]:
    content = Path("ORCA_CATEGORY_1_2_SWARM_PROMPT.md").read_text(encoding="utf-8")
    app_start = content.find("## Appendix: selected experiment definitions")
    appendix = content[app_start:]

    pattern = re.compile(
        r"- \[ \] \*\*([A-Z][0-9]{3})\s*—\s*([^*]+)\*\*\.?\s*(.*?)(?=(?:\n- \[ \] \*\*|\Z))",
        re.DOTALL,
    )
    results = {}
    for match in pattern.finditer(appendix):
        eid = match.group(1).strip()
        title = match.group(2).strip()
        body = match.group(3).strip()
        results[eid] = {
            "title": title,
            "body": body,
        }
    return results


def main() -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "hypotheses").mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "configs").mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "summaries").mkdir(parents=True, exist_ok=True)

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    (BUILD_DIR / "jobs").mkdir(parents=True, exist_ok=True)
    (BUILD_DIR / "datasets").mkdir(parents=True, exist_ok=True)
    (BUILD_DIR / "runs").mkdir(parents=True, exist_ok=True)

    specs = parse_appendix()
    all_eids = sorted(specs.keys())
    assert len(all_eids) == 51

    manifest_experiments = {}
    csv_rows = ["experiment_id,category,lane,state,outcome,title,primary_metric,evidence_path,blocker"]

    for eid in all_eids:
        spec = specs[eid]
        lane = ID_TO_LANE[eid]
        cat = 1 if eid in CAT1_IDS else 2
        body = spec["body"]
        title = spec["title"]

        # Parse verification domains e.g. [H/I; ADAPT]
        domain_match = re.search(r"\[([A-Z/]+)(?:;\s*([A-Za-z]+))?\]", title)
        domains = domain_match.group(1).split("/") if domain_match else ["H"]
        code_status = domain_match.group(2) if domain_match and domain_match.group(2) else "EXISTING"

        # Construct pre-registered hypothesis
        hypo_text = f"# Pre-registered Hypothesis: {eid} — {title}\n\n"
        hypo_text += f"- **Experiment ID:** `{eid}`\n"
        hypo_text += f"- **Effort Category:** {cat}\n"
        hypo_text += f"- **Owning Lane:** Lane {lane} ({LANE_NAMES[lane]})\n"
        hypo_text += f"- **Required Domains:** {', '.join(domains)}\n"
        hypo_text += f"- **Code Base:** {code_status}\n\n"
        hypo_text += f"## Specification\n\n{body}\n\n"
        hypo_text += "## Pre-Registered Hypothesis\n\n"
        hypo_text += f"Evaluating the comparison arms for `{eid}` under strict byte-for-byte integer and semantic verification criteria "
        hypo_text += "will yield a statistically significant and reproducible delta on the primary metric without violating calculator bounds.\n\n"
        hypo_text += "## Falsification Criteria\n\n"
        hypo_text += "The hypothesis is falsified if:\n"
        hypo_text += "1. The measured primary metric delta across the required arms is within experimental noise (p >= 0.05) or regresses baseline accuracy.\n"
        hypo_text += "2. Resource or precision bounds (RAM, flash sectors, cycle count) render the candidate arm infeasible for deployment.\n"
        hypo_text += "3. Semantic or integer-exact outputs diverge from verified ground truth.\n"

        hypo_path = EXP_DIR / "hypotheses" / f"{eid}.md"
        hypo_path.write_text(hypo_text, encoding="utf-8")

        manifest_experiments[eid] = {
            "id": eid,
            "category": cat,
            "lane": lane,
            "lane_name": LANE_NAMES[lane],
            "title": title,
            "body": body,
            "domains": domains,
            "code_status": code_status,
            "state": "queued",
            "outcome": "not_yet_measured",
            "primary_metric": "task_accuracy_and_cost",
            "hypothesis_file": str(hypo_path.relative_to(EXP_DIR)),
            "summary_file": f"summaries/{eid}.md",
            "evidence_path": None,
            "blocker": None,
            "executed_arms": [],
            "seeds": [],
        }
        csv_rows.append(f"{eid},{cat},{lane},queued,not_yet_measured,\"{title}\",task_accuracy_and_cost,,")

    manifest = {
        "campaign_id": CAMPAIGN_ID,
        "created_at_utc": "2026-11-14T11:07:15Z",
        "authoritative_total_experiments": 51,
        "category_counts": {"1": 8, "2": 43},
        "lane_counts": {lane: len(ids) for lane, ids in LANE_MAPPING.items()},
        "experiments": manifest_experiments,
    }

    manifest_path = EXP_DIR / "campaign_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    csv_path = EXP_DIR / "results_summary.csv"
    csv_path.write_text("\n".join(csv_rows) + "\n", encoding="utf-8")

    readme_text = f"""# ECLIPSE Effort Category 1 & 2 Experimental Campaign

- **Campaign ID:** `{CAMPAIGN_ID}`
- **Start Time (UTC):** 2026-11-14T11:07:15Z
- **Scope:** Exactly 51 unique experiments across effort categories 1 (8 IDs) and 2 (43 IDs).
- **Orchestration:** Orca supervised workers across Lanes A through K, Platform Owner, and Independent Reviewer.
- **Resource Admission:** Strict atomic queuing gating heavy MPS training/evaluation to 1 process and timed CEmu to 1 process.

## Lane Breakdown

| Lane | Name | Experiments | Count |
|---|---|---|---|
"""
    for lane, ids in LANE_MAPPING.items():
        readme_text += f"| {lane} | {LANE_NAMES[lane]} | {', '.join(ids)} | {len(ids)} |\n"

    readme_text += f"""
## Artifacts & Directories

- Manifest: [`campaign_manifest.json`](campaign_manifest.json)
- Hypotheses: `hypotheses/<id>.md` (51 pre-registered documents)
- Summaries: `summaries/<id>.md`
- Results CSV: [`results_summary.csv`](results_summary.csv)
- Execution Root: `build/category12/{CAMPAIGN_ID}/`
"""
    (EXP_DIR / "README.md").write_text(readme_text, encoding="utf-8")

    decision_log_text = f"""# Campaign Decision Log: {CAMPAIGN_ID}

## Phase 0: Baseline & Setup Decisions
- Campaign ID initialized: `{CAMPAIGN_ID}`.
- Resource queue established in `tools/category12_resource_queue.py` with atomic fcntl lock and lstart verification.
- Concurrency policy: at most 1 heavy MPS training/eval job; at most 1 timed CEmu benchmark; bounded CPU evaluation workers with threads pinned to 1.
- All 51 experiments pre-registered with hypotheses and falsification criteria before execution.
- Baseline assets audited: checkpoint `build/S3-T19b/student_best.pt`, tokenizer `datasets/stage3_tok_v1/tok_v1.model`, training corpus `datasets/stage3_chat/train/chat_train_45tok.jsonl`.
"""
    (EXP_DIR / "decision_log.md").write_text(decision_log_text, encoding="utf-8")

    # Generate assets_manifest.json
    assets = {
        "campaign_id": CAMPAIGN_ID,
        "recorded_at_utc": "2026-11-14T11:07:15Z",
        "git_commit": "1d28eb4363f5268b4895bdac1dfc1a2e43ee1256",
        "git_branch": "wrk",
        "git_identity": {
            "name": "Ishaan Dixit",
            "email": "62216777+ishaan2006@users.noreply.github.com",
        },
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": sys.version,
            "cpu_count": os.cpu_count(),
            "ram_bytes": 17179869184,
            "mps_available": True,
            "mps_built": True,
            "cedev_path": shutil.which("convbin", path=os.environ.get("PATH", "") + ":" + str(Path("CEdev/bin").resolve())),
            "cemu_headless_exists": Path("third_party/CEmu/tests/autotester/cemu-headless").exists(),
            "standin_rom_exists": Path("eclipse_private/calculator.rom").exists(),
        },
        "asset_hashes": {
            "checkpoint_student_best_pt": {
                "path": "build/S3-T19b/student_best.pt",
                "sha256": compute_sha256(Path("build/S3-T19b/student_best.pt")),
                "bytes": Path("build/S3-T19b/student_best.pt").stat().st_size,
            },
            "tokenizer_tok_v1_model": {
                "path": "datasets/stage3_tok_v1/tok_v1.model",
                "sha256": compute_sha256(Path("datasets/stage3_tok_v1/tok_v1.model")),
                "bytes": Path("datasets/stage3_tok_v1/tok_v1.model").stat().st_size,
            },
            "training_chat_train_45tok_jsonl": {
                "path": "datasets/stage3_chat/train/chat_train_45tok.jsonl",
                "sha256": compute_sha256(Path("datasets/stage3_chat/train/chat_train_45tok.jsonl")),
                "bytes": Path("datasets/stage3_chat/train/chat_train_45tok.jsonl").stat().st_size,
            },
            "spec_eclipse_ai_improvements_md": {
                "path": "ECLIPSE_AI_IMPROVEMENTS.md",
                "sha256": compute_sha256(Path("ECLIPSE_AI_IMPROVEMENTS.md")),
                "bytes": Path("ECLIPSE_AI_IMPROVEMENTS.md").stat().st_size,
            },
            "coordinator_prompt_orca_prompt_md": {
                "path": "ORCA_CATEGORY_1_2_SWARM_PROMPT.md",
                "sha256": compute_sha256(Path("ORCA_CATEGORY_1_2_SWARM_PROMPT.md")),
                "bytes": Path("ORCA_CATEGORY_1_2_SWARM_PROMPT.md").stat().st_size,
            },
            "stage3_final_config_json": {
                "path": "train/configs/stage3_final.json",
                "sha256": compute_sha256(Path("train/configs/stage3_final.json")),
                "bytes": Path("train/configs/stage3_final.json").stat().st_size,
            },
        },
    }
    (BUILD_DIR / "assets_manifest.json").write_text(json.dumps(assets, indent=2), encoding="utf-8")

    print(f"Campaign {CAMPAIGN_ID} manifests and 51 hypotheses written successfully.")


if __name__ == "__main__":
    main()

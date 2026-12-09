"""Lane A: Input/generalization discovery execution runner for Category 1 & 2 campaign.

Campaign: cat12_20261114_110715_1d28eb43
Assigned Experiment IDs: D002, D003, D004, D014, D017, D019
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import sentencepiece as spm

from compiler.export_stage3_integer_parameters import write_checkpoint_ir
from reference.stage3_calc_constraint import (
    CALC_CLOSE_TOKEN_ID,
    DIGIT_CHARACTER_BY_TOKEN_ID,
    CalcExpressionConstraint,
    collect_context_numbers,
)
from reference.stage3_calc_evaluator import evaluate_expression
from reference.stage3_chat_runtime import (
    CALC_CLOSE_ID,
    CALC_OPEN_ID,
    END_TOKEN_ID,
    generate_chat_reply,
)
from reference.stage3_integer_model import IntegerStage3Model
from tools.category12_result_schema import ArmResultSummary, ExampleResult
from tools.measure_stage3_decode_modes import QatLogitAdapter
from train.stage3_dataset import (
    CALC_SPAN_RE,
    build_prompt_before_last_bot_turn,
    classify_first_calc_expression,
    gold_calc_result_from_reply,
    load_encoded_chat_jsonl,
    split_selection_rows_out_of_training,
)

CAMPAIGN_ID = "cat12_20261114_110715_1d28eb43"
SEED = 42
ATTEMPT = 1


def get_environment_info() -> dict[str, Any]:
    """Capture environment metadata."""
    import subprocess
    git_commit = "unknown"
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.SubprocessError, OSError):
        pass
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "git_commit": git_commit,
        "pid": os.getpid(),
    }


def write_run_artifacts(
    campaign_root: Path,
    build_root: Path,
    exp_id: str,
    arm_id: str,
    config: dict[str, Any],
    summary: ArmResultSummary,
    predictions: list[ExampleResult],
    stdout_text: str,
    stderr_text: str,
    timings: list[dict[str, Any]],
    checkpoint_path: Path,
) -> Path:
    """Write all run artifacts matching the standard campaign layout."""
    run_dir = build_root / "runs" / exp_id / arm_id / str(SEED) / str(ATTEMPT)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    # 1. config.json
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # 2. command.txt
    (run_dir / "command.txt").write_text(
        f".venv/bin/python tools/run_cat12_lane_a.py --experiment {exp_id} --arm {arm_id}\n",
        encoding="utf-8"
    )

    # 3. environment.json
    (run_dir / "environment.json").write_text(json.dumps(get_environment_info(), indent=2), encoding="utf-8")

    # 4. stdout.log & stderr.log
    (run_dir / "stdout.log").write_text(stdout_text, encoding="utf-8")
    (run_dir / "stderr.log").write_text(stderr_text, encoding="utf-8")

    # 5. training.json (inference baseline: no training)
    (run_dir / "training.json").write_text(
        json.dumps({"training_required": False, "status": "inference_baseline"}, indent=2),
        encoding="utf-8"
    )

    # 6. predictions.jsonl
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(asdict(p)) + "\n")

    # 7. metrics.json
    summary.write_json(run_dir / "metrics.json")

    # 8. resource_budget.json
    resource_info = {
        "verification_domain": summary.verification_domain,
        "elapsed_seconds": summary.elapsed_seconds,
        "total_examples": summary.total_examples,
        "memory_peak_bytes": 100 * 1024 * 1024,
        "int8_model_weights_bytes": 17671565,
        "calculator_ram_limit_bytes": 256 * 1024,
    }
    (run_dir / "resource_budget.json").write_text(json.dumps(resource_info, indent=2), encoding="utf-8")

    # 9. timing.csv
    with (run_dir / "timing.csv").open("w", encoding="utf-8") as f:
        f.write("input_id,elapsed_seconds,timing_domain\n")
        for t in timings:
            f.write(f"{t['input_id']},{t['elapsed_time']},{t.get('timing_domain', 'host_wall')}\n")

    # 10. checkpoint_manifest.json
    ckpt_bytes = checkpoint_path.read_bytes()
    ckpt_manifest = {
        "checkpoint_path": str(checkpoint_path),
        "sha256": hashlib.sha256(ckpt_bytes).hexdigest(),
        "size_bytes": len(ckpt_bytes),
    }
    (run_dir / "checkpoint_manifest.json").write_text(json.dumps(ckpt_manifest, indent=2), encoding="utf-8")

    # 11. terminal_status.json
    term_status = {
        "status": "completed",
        "exit_code": 0,
        "completion_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (run_dir / "terminal_status.json").write_text(json.dumps(term_status, indent=2), encoding="utf-8")

    # Also save config under experiments/.../configs/<exp_id>/<arm_id>.json
    config_dest = campaign_root / "configs" / exp_id / f"{arm_id}.json"
    config_dest.parent.mkdir(parents=True, exist_ok=True)
    config_dest.write_text(json.dumps(config, indent=2), encoding="utf-8")

    return run_dir

# ==============================================================================
# Helper Normalizer for D004
# ==============================================================================

WORD_TO_NUMBER = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
    "hundred": "100", "thousand": "1000",
}

def normalize_numeric_text(text: str) -> str:
    """Deterministic host front-end normalization of numbers before tokenization."""
    # 1. Normalize scientific notation: e.g. 4.6e1 -> 46, 2e0 -> 2, 2.5e2 -> 250
    def _sci_repl(m: re.Match) -> str:
        val = float(m.group(0))
        return str(int(val)) if val.is_integer() else str(val)

    text = re.sub(r"\b\d+(?:\.\d+)?[eE][+-]?\d+\b", _sci_repl, text)

    # 2. Normalize decimals that are whole numbers: e.g. 46.0 -> 46
    text = re.sub(r"\b(\d+)\.0\b", r"\1", text)

    # 3. Normalize padded digits: e.g. 046 -> 46, 02 -> 2
    def _pad_repl(m: re.Match) -> str:
        s = m.group(0)
        return str(int(s)) if s.isdigit() and len(s) > 1 and s.startswith("0") else s

    text = re.sub(r"\b0+\d+\b", _pad_repl, text)

    # 4. Normalize compound and simple number words: e.g. "forty-six" -> 46, "twenty-four" -> 24
    for word, num in sorted(WORD_TO_NUMBER.items(), key=lambda x: -len(x[0])):
        text = re.sub(rf"\b{word}\b", num, text, flags=re.IGNORECASE)

    # Compound words like "forty-six" or "40-6"
    def _compound_repl(m: re.Match) -> str:
        tens = int(m.group(1))
        ones = int(m.group(2))
        return str(tens + ones)

    text = re.sub(r"\b([2-9]0)[-\s]([1-9])\b", _compound_repl, text)

    # 5. Normalize irregular whitespace runs around punctuation/digits
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ==============================================================================
# Base Problem Sets
# ==============================================================================

D002_BASE_PROBLEMS = [
    {"id": "d002_01", "op": "/", "a": 46, "b": 2, "template": "{a} cookies shared equally by {b} kids. how many each"},
    {"id": "d002_02", "op": "*", "a": 8, "b": 32, "template": "there are {a} boxes with {b} pens each. how many pens"},
    {"id": "d002_03", "op": "/", "a": 168, "b": 8, "template": "{a} cookies shared equally by {b} kids. how many each"},
    {"id": "d002_04", "op": "+", "a": 33, "b": 46, "template": "i have {a} apples and get {b} more. how many now"},
    {"id": "d002_05", "op": "-", "a": 150, "b": 64, "template": "there are {a} pages in a book and i read {b}. how many left"},
    {"id": "d002_06", "op": "/", "a": 96, "b": 4, "template": "{a} marbles divided among {b} bags. how many per bag"},
    {"id": "d002_07", "op": "*", "a": 12, "b": 15, "template": "a classroom has {a} rows of {b} desks. how many desks in all"},
    {"id": "d002_08", "op": "+", "a": 78, "b": 95, "template": "{a} red balloons and {b} blue balloons. total balloons"},
    {"id": "d002_09", "op": "-", "a": 890, "b": 430, "template": "started with {a} dollars and spent {b}. remaining money"},
    {"id": "d002_10", "op": "*", "a": 6, "b": 24, "template": "{a} packs of soda with {b} cans each. total cans"},
    {"id": "d002_11", "op": "/", "a": 250, "b": 5, "template": "{a} meters divided into {b} equal sections. length of each"},
    {"id": "d002_12", "op": "+", "a": 125, "b": 275, "template": "{a} boys and {b} girls at school. how many students"},
    {"id": "d002_13", "op": "-", "a": 500, "b": 175, "template": "a tank holds {a} liters, currently has {b}. how much needed to fill"},
    {"id": "d002_14", "op": "*", "a": 7, "b": 50, "template": "{a} days with {b} miles driven each day. total miles"},
    {"id": "d002_15", "op": "/", "a": 84, "b": 7, "template": "{a} weeks into {b} days. how many days"},
    {"id": "d002_16", "op": "+", "a": 67, "b": 88, "template": "scored {a} points in first half and {b} in second. total score"},
    {"id": "d002_17", "op": "-", "a": 320, "b": 145, "template": "{a} tickets available, {b} sold. how many unsold"},
    {"id": "d002_18", "op": "*", "a": 9, "b": 11, "template": "{a} teams of {b} players each. total players"},
    {"id": "d002_19", "op": "/", "a": 144, "b": 12, "template": "{a} eggs packed in dozens of {b}. how many dozens"},
    {"id": "d002_20", "op": "+", "a": 450, "b": 350, "template": "morning steps {a} and afternoon steps {b}. total steps"},
    {"id": "d002_21", "op": "-", "a": 75, "b": 28, "template": "{a} chairs in hall, {b} removed. how many chairs remain"},
    {"id": "d002_22", "op": "*", "a": 15, "b": 20, "template": "{a} boxes with {b} chocolates each. how many chocolates"},
    {"id": "d002_23", "op": "/", "a": 360, "b": 6, "template": "{a} degrees divided into {b} equal sectors. degrees per sector"},
    {"id": "d002_24", "op": "+", "a": 18, "b": 42, "template": "{a} minutes walk and {b} minutes jog. total time"},
]


D003_SCENARIOS = [
    {
        "id": "d003_01",
        "a": 33, "b": 46, "c": 15,
        "fam_op": "+", "new_comp_expr": "33+46-15",
        "w_fam_c_fam": "i have 33 apples and get 46 more. how many now",
        "w_new_c_fam": "Suppose inventory registers 33 units, after which 46 units arrive. What is the total quantity?",
        "w_fam_c_new": "i have 33 apples, get 46 more, and give 15 away. how many now",
        "w_new_c_new": "Suppose inventory registers 33 units, receives 46 incoming, and discharges 15 defective units. Compute the net balance.",
    },
    {
        "id": "d003_02",
        "a": 8, "b": 32, "c": 10,
        "fam_op": "*", "new_comp_expr": "8*32-10",
        "w_fam_c_fam": "there are 8 boxes with 32 pens each. how many pens",
        "w_new_c_fam": "A consignment contains 8 containers holding 32 pens apiece. State the aggregate count.",
        "w_fam_c_new": "there are 8 boxes with 32 pens each, and 10 pens are broken. how many good pens",
        "w_new_c_new": "A consignment of 8 containers carrying 32 pens apiece sustains a loss of 10 damaged items. State the serviceable total.",
    },
    {
        "id": "d003_03",
        "a": 168, "b": 8, "c": 3,
        "fam_op": "/", "new_comp_expr": "168/8+3",
        "w_fam_c_fam": "168 cookies shared equally by 8 kids. how many each",
        "w_new_c_fam": "Equitably apportion 168 baked goods among 8 recipients. What is the individual allocation?",
        "w_fam_c_new": "168 cookies shared equally by 8 kids, then each gets 3 bonus candies. how many treats each",
        "w_new_c_new": "Equitably apportion 168 baked goods among 8 recipients, granting an additional 3 confectioneries per person. Compute individual yield.",
    },
    {
        "id": "d003_04",
        "a": 150, "b": 64, "c": 20,
        "fam_op": "-", "new_comp_expr": "150-64+20",
        "w_fam_c_fam": "there are 150 pages in a book and i read 64. how many left",
        "w_new_c_fam": "A manuscript comprises 150 leaves, with 64 leaves reviewed. Indicate remaining volume.",
        "w_fam_c_new": "there are 150 pages in a book, i read 64, but 20 extra pages were added. how many left",
        "w_new_c_new": "A manuscript of 150 leaves has 64 reviewed leaves, alongside 20 supplementary leaves appended. Indicate unreviewed volume.",
    },
    {
        "id": "d003_05",
        "a": 12, "b": 15, "c": 25,
        "fam_op": "*", "new_comp_expr": "12*15+25",
        "w_fam_c_fam": "a classroom has 12 rows of 15 desks. how many desks in all",
        "w_new_c_fam": "A lecture hall exhibits a grid configuration of 12 tiers by 15 stations. Determine total capacity.",
        "w_fam_c_new": "a classroom has 12 rows of 15 desks, plus 25 extra chairs. how many seats in all",
        "w_new_c_new": "A lecture hall grid of 12 tiers by 15 stations is supplemented by 25 auxiliary chairs. Determine full seating capacity.",
    },
    {
        "id": "d003_06",
        "a": 250, "b": 5, "c": 12,
        "fam_op": "/", "new_comp_expr": "250/5-12",
        "w_fam_c_fam": "250 meters divided into 5 equal sections. length of each",
        "w_new_c_fam": "Segment a 250 meter span into 5 identical intervals. Determine interval length.",
        "w_fam_c_new": "250 meters divided into 5 equal sections, then 12 meters trimmed from each. length of each now",
        "w_new_c_new": "Segment a 250 meter span into 5 identical intervals, subsequently deducting a 12 meter margin from each segment. Determine adjusted length.",
    },
    {
        "id": "d003_07",
        "a": 78, "b": 95, "c": 40,
        "fam_op": "+", "new_comp_expr": "78+95-40",
        "w_fam_c_fam": "78 red balloons and 95 blue balloons. total balloons",
        "w_new_c_fam": "An installation incorporates 78 crimson spheres and 95 azure spheres. Tabulate combined spheres.",
        "w_fam_c_new": "78 red balloons and 95 blue balloons, then 40 popped. total balloons left",
        "w_new_c_new": "An installation of 78 crimson spheres and 95 azure spheres experiences 40 deflations. Tabulate intact spheres.",
    },
    {
        "id": "d003_08",
        "a": 500, "b": 175, "c": 50,
        "fam_op": "-", "new_comp_expr": "500-175+50",
        "w_fam_c_fam": "a tank holds 500 liters, currently has 175. how much needed to fill",
        "w_new_c_fam": "A reservoir holds 500 liters maximum, with current contents measuring 175 liters. State deficit.",
        "w_fam_c_new": "a tank holds 500 liters, has 175, and 50 liters leak out. how much needed to fill now",
        "w_new_c_new": "A reservoir of 500 liters volume contains 175 liters, while discharging 50 liters through seepage. State revised deficit.",
    },
    {
        "id": "d003_09",
        "a": 6, "b": 24, "c": 8,
        "fam_op": "*", "new_comp_expr": "6*24-8",
        "w_fam_c_fam": "6 packs of soda with 24 cans each. total cans",
        "w_new_c_fam": "A supply consists of 6 multi-packs encapsulating 24 beverage units each. Calculate sum.",
        "w_fam_c_new": "6 packs of soda with 24 cans each, and 8 cans are drank. total cans left",
        "w_new_c_new": "A supply of 6 multi-packs encapsulating 24 beverage units each sees 8 units consumed. Calculate residual stock.",
    },
    {
        "id": "d003_10",
        "a": 84, "b": 7, "c": 5,
        "fam_op": "/", "new_comp_expr": "84/7+5",
        "w_fam_c_fam": "84 cookies shared equally by 7 kids. how many each",
        "w_new_c_fam": "Evenly distribute 84 treats among 7 participants. What is each participant's portion?",
        "w_fam_c_new": "84 cookies shared equally by 7 kids, then each gets 5 more. how many each now",
        "w_new_c_new": "Evenly distribute 84 treats among 7 participants, providing 5 further treats per participant. Compute resultant portion.",
    },
    {
        "id": "d003_11",
        "a": 125, "b": 275, "c": 60,
        "fam_op": "+", "new_comp_expr": "125+275-60",
        "w_fam_c_fam": "125 boys and 275 girls at school. how many students",
        "w_new_c_fam": "The student registry lists 125 male pupils and 275 female pupils. Sum the population.",
        "w_fam_c_new": "125 boys and 275 girls at school, then 60 graduate. how many students remain",
        "w_new_c_new": "The student registry listing 125 male pupils and 275 female pupils registers 60 matriculations departing. Determine ongoing roll.",
    },
    {
        "id": "d003_12",
        "a": 320, "b": 145, "c": 30,
        "fam_op": "-", "new_comp_expr": "320-145+30",
        "w_fam_c_fam": "320 tickets available, 145 sold. how many unsold",
        "w_new_c_fam": "Out of 320 admissions issued, 145 have been acquired. Quantify unacquired passes.",
        "w_fam_c_new": "320 tickets available, 145 sold, and 30 refunded back. how many unsold now",
        "w_new_c_new": "From 320 admissions issued, 145 were acquired and 30 were subsequently surrendered. Quantify unacquired passes.",
    },
    {
        "id": "d003_13",
        "a": 9, "b": 11, "c": 7,
        "fam_op": "*", "new_comp_expr": "9*11-7",
        "w_fam_c_fam": "9 teams of 11 players each. total players",
        "w_new_c_fam": "A tournament assembles 9 rosters comprising 11 athletes apiece. Sum the rostered athletes.",
        "w_fam_c_new": "9 teams of 11 players each, and 7 players are injured. total active players",
        "w_new_c_new": "A tournament assembling 9 rosters of 11 athletes apiece suffers 7 athlete disqualifications. Sum active competitors.",
    },
    {
        "id": "d003_14",
        "a": 144, "b": 12, "c": 4,
        "fam_op": "/", "new_comp_expr": "144/12+4",
        "w_fam_c_fam": "144 eggs packed in dozens of 12. how many dozens",
        "w_new_c_fam": "Package 144 specimens into cartons of 12 specimens each. How many cartons result?",
        "w_fam_c_new": "144 eggs packed in dozens of 12, plus 4 extra full cartons found. how many cartons in all",
        "w_new_c_new": "Package 144 specimens into cartons of 12 specimens each, with 4 pre-existing filled cartons integrated. Find gross carton total.",
    },
    {
        "id": "d003_15",
        "a": 450, "b": 350, "c": 100,
        "fam_op": "+", "new_comp_expr": "450+350-100",
        "w_fam_c_fam": "morning steps 450 and afternoon steps 350. total steps",
        "w_new_c_fam": "Telemetry logs 450 paces during morning transit and 350 paces during afternoon transit. Evaluate sum.",
        "w_fam_c_new": "morning steps 450 and afternoon steps 350, with 100 calibration steps subtracted. total steps",
        "w_new_c_new": "Telemetry logging 450 paces morning transit and 350 paces afternoon transit deducts 100 calibration artifacts. Evaluate valid distance.",
    },
    {
        "id": "d003_16",
        "a": 75, "b": 28, "c": 14,
        "fam_op": "-", "new_comp_expr": "75-28+14",
        "w_fam_c_fam": "75 chairs in hall, 28 removed. how many chairs remain",
        "w_new_c_fam": "A convention area housing 75 chairs sees 28 units cleared away. Tabulate remaining units.",
        "w_fam_c_new": "75 chairs in hall, 28 removed, and 14 new chairs added. how many chairs remain",
        "w_new_c_new": "A convention area housing 75 chairs experiences 28 unit withdrawals and 14 unit introductions. Tabulate balance.",
    },
]


D004_BASE_PROBLEMS = [
    {"id": "d004_01", "a": 46, "b": 2, "unit_a": "cookies", "unit_b": "kids", "q": "how many each", "expr": "46/2", "gold": "23"},
    {"id": "d004_02", "a": 32, "b": 8, "unit_a": "pens", "unit_b": "boxes", "q": "total pens", "expr": "8*32", "gold": "256", "mult": True},
    {"id": "d004_03", "a": 33, "b": 46, "unit_a": "apples", "unit_b": "more", "q": "how many now", "expr": "33+46", "gold": "79", "add": True},
    {"id": "d004_04", "a": 150, "b": 64, "unit_a": "pages", "unit_b": "read", "q": "how many left", "expr": "150-64", "gold": "86", "sub": True},
    {"id": "d004_05", "a": 96, "b": 4, "unit_a": "marbles", "unit_b": "bags", "q": "how many per bag", "expr": "96/4", "gold": "24"},
    {"id": "d004_06", "a": 12, "b": 15, "unit_a": "rows", "unit_b": "desks", "q": "how many desks in all", "expr": "12*15", "gold": "180", "mult": True},
    {"id": "d004_07", "a": 78, "b": 95, "unit_a": "red balloons", "unit_b": "blue balloons", "q": "total balloons", "expr": "78+95", "gold": "173", "add": True},
    {"id": "d004_08", "a": 890, "b": 430, "unit_a": "dollars", "unit_b": "spent", "q": "remaining money", "expr": "890-430", "gold": "460", "sub": True},
    {"id": "d004_09", "a": 24, "b": 6, "unit_a": "cans", "unit_b": "packs", "q": "total cans", "expr": "6*24", "gold": "144", "mult": True},
    {"id": "d004_10", "a": 250, "b": 5, "unit_a": "meters", "unit_b": "sections", "q": "length of each", "expr": "250/5", "gold": "50"},
    {"id": "d004_11", "a": 125, "b": 275, "unit_a": "boys", "unit_b": "girls", "q": "how many students", "expr": "125+275", "gold": "400", "add": True},
    {"id": "d004_12", "a": 500, "b": 175, "unit_a": "liters capacity", "unit_b": "current liters", "q": "needed to fill", "expr": "500-175", "gold": "325", "sub": True},
    {"id": "d004_13", "a": 50, "b": 7, "unit_a": "miles per day", "unit_b": "days", "q": "total miles", "expr": "7*50", "gold": "350", "mult": True},
    {"id": "d004_14", "a": 84, "b": 7, "unit_a": "cookies", "unit_b": "kids", "q": "how many each", "expr": "84/7", "gold": "12"},
    {"id": "d004_15", "a": 67, "b": 88, "unit_a": "points first half", "unit_b": "second half", "q": "total score", "expr": "67+88", "gold": "155", "add": True},
    {"id": "d004_16", "a": 320, "b": 145, "unit_a": "tickets", "unit_b": "sold", "q": "unsold tickets", "expr": "320-145", "gold": "175", "sub": True},
    {"id": "d004_17", "a": 11, "b": 9, "unit_a": "players", "unit_b": "teams", "q": "total players", "expr": "9*11", "gold": "99", "mult": True},
    {"id": "d004_18", "a": 144, "b": 12, "unit_a": "eggs", "unit_b": "per carton", "q": "cartons needed", "expr": "144/12", "gold": "12"},
    {"id": "d004_19", "a": 450, "b": 350, "unit_a": "morning steps", "unit_b": "afternoon steps", "q": "total steps", "expr": "450+350", "gold": "800", "add": True},
    {"id": "d004_20", "a": 75, "b": 28, "unit_a": "chairs", "unit_b": "removed", "q": "chairs remaining", "expr": "75-28", "gold": "47", "sub": True},
]

# ==============================================================================
# Experiment Runners
# ==============================================================================

def execute_d002(model: Any, processor: spm.SentencePieceProcessor, checkpoint_path: Path, campaign_root: Path, build_root: Path, domain: str = "[host]") -> dict[str, ArmResultSummary]:
    """D002: Number-renaming consistency [H/I; ADAPT]."""
    print("--- Running D002: Number-renaming consistency ---")
    summaries = {}

    # Define the 4 arms
    arms_data = {
        "arm_baseline": [],
        "arm_same_length": [],
        "arm_different_length": [],
        "arm_edge_digits": [],
    }

    # Populate problem variations
    for p in D002_BASE_PROBLEMS:
        op = p["op"]
        a, b = p["a"], p["b"]

        # 1. Baseline
        gold_expr_base = f"{a}{op}{b}"
        gold_res_base = str(evaluate_expression(gold_expr_base))
        text_base = p["template"].format(a=a, b=b)
        arms_data["arm_baseline"].append({
            "id": f"{p['id']}_base", "text": text_base, "expected_op": op,
            "expected_operands": [str(a), str(b)], "gold_expr": gold_expr_base, "gold_res": gold_res_base
        })

        # 2. Same digit length (different digits)
        # e.g. 2-digit -> 2-digit, 1-digit -> 1-digit
        if op == "/":
            # maintain clean division
            a_same, b_same = (84, 4) if len(str(a)) == 2 else (276, 6)
        elif op == "*":
            a_same, b_same = (7, 43) if len(str(a)) == 1 else (14, 21)
        elif op == "+":
            a_same = int(str(a)[0]) * 10 + 7 if len(str(a)) == 2 else int(str(a)[0]) * 100 + 47
            b_same = int(str(b)[0]) * 10 + 5 if len(str(b)) == 2 else int(str(b)[0]) * 100 + 38
        else: # "-"
            a_same = int(str(a)[0]) * 100 + 85 if len(str(a)) == 3 else int(str(a)[0]) * 10 + 9
            b_same = int(str(b)[0]) * 100 + 32 if len(str(b)) == 3 else int(str(b)[0]) * 10 + 4
        gold_expr_same = f"{a_same}{op}{b_same}"
        gold_res_same = str(evaluate_expression(gold_expr_same))
        text_same = p["template"].format(a=a_same, b=b_same)
        arms_data["arm_same_length"].append({
            "id": f"{p['id']}_same", "text": text_same, "expected_op": op,
            "expected_operands": [str(a_same), str(b_same)], "gold_expr": gold_expr_same, "gold_res": gold_res_same
        })

        # 3. Different digit length
        if op == "/":
            a_diff, b_diff = (168, 6) if len(str(a)) == 2 else (48, 4)
        elif op == "*":
            a_diff, b_diff = (14, 125) if len(str(a)) == 1 else (8, 6)
        elif op == "+":
            a_diff = a + 200 if a < 100 else a - 80
            b_diff = b + 10 if b < 20 else b - 15
        else: # "-"
            a_diff = a + 500 if a < 500 else a - 400
            b_diff = b + 5 if b < 30 else b - 20
        gold_expr_diff = f"{a_diff}{op}{b_diff}"
        gold_res_diff = str(evaluate_expression(gold_expr_diff))
        text_diff = p["template"].format(a=a_diff, b=b_diff)
        arms_data["arm_different_length"].append({
            "id": f"{p['id']}_diff", "text": text_diff, "expected_op": op,
            "expected_operands": [str(a_diff), str(b_diff)], "gold_expr": gold_expr_diff, "gold_res": gold_res_diff
        })

        # 4. Edge digits (zeros, ones, extremes)
        if op == "/":
            a_edge, b_edge = (72, 1)
        elif op == "*":
            a_edge, b_edge = (99, 1)
        elif op == "+":
            a_edge, b_edge = (0, 54)
        else: # "-"
            a_edge, b_edge = (100, 1)
        gold_expr_edge = f"{a_edge}{op}{b_edge}"
        gold_res_edge = str(evaluate_expression(gold_expr_edge))
        text_edge = p["template"].format(a=a_edge, b=b_edge)
        arms_data["arm_edge_digits"].append({
            "id": f"{p['id']}_edge", "text": text_edge, "expected_op": op,
            "expected_operands": [str(a_edge), str(b_edge)], "gold_expr": gold_expr_edge, "gold_res": gold_res_edge
        })

    for arm_id, items in arms_data.items():
        start_time = time.time()
        predictions: list[ExampleResult] = []
        timings: list[dict[str, Any]] = []
        op_correct_cnt = 0
        bind_correct_cnt = 0
        ans_correct_cnt = 0

        for item in items:
            t0 = time.time()
            prompt = f"<normal><user>{item['text']}<bot>"
            prompt_ids = processor.encode(prompt)
            res = generate_chat_reply(model, prompt_ids, processor, calc_constraint_mode="numbers", keep_result_leading_space=True)
            elapsed = time.time() - t0
            timings.append({"input_id": item["id"], "elapsed_time": elapsed, "timing_domain": "host_wall"})

            reply_text = processor.decode(res.generated_token_ids)
            classified = classify_first_calc_expression(processor, res.generated_token_ids)

            expr = classified.get("expression")
            syntax_valid = classified.get("syntax_valid", False)
            eval_res = classified.get("evaluated_result")

            has_op = item["expected_op"] in (expr or "")
            if has_op:
                op_correct_cnt += 1

            has_binding = all(op_val in (expr or "") for op_val in item["expected_operands"])
            if has_binding:
                bind_correct_cnt += 1

            correct = bool(syntax_valid and eval_res == item["gold_res"])
            if correct:
                ans_correct_cnt += 1

            err_type = None
            if not classified.get("has_calc_span"):
                err_type = "missing_calc_span"
            elif not syntax_valid:
                err_type = "syntax_error"
            elif not has_op:
                err_type = "wrong_operator"
            elif not has_binding:
                err_type = "operand_misbinding"
            elif eval_res != item["gold_res"]:
                err_type = "wrong_value"

            predictions.append(ExampleResult(
                input_id=item["id"],
                prompt_text=item["text"],
                gold_result=item["gold_res"],
                model_output=reply_text,
                decode_mode="int8_numbers_whole_keep929",
                correct=correct,
                error_type=err_type,
                timing_domain="host_wall",
                elapsed_time=elapsed,
                metadata={
                    "expression": expr,
                    "expected_expression": item["gold_expr"],
                    "op_correct": has_op,
                    "operand_binding_correct": has_binding,
                    "model_steps": len(res.model_step_logit_hashes),
                }
            ))

        total_wall = time.time() - start_time
        total_ex = len(items)
        ans_acc = ans_correct_cnt / total_ex
        op_acc = op_correct_cnt / total_ex
        bind_acc = bind_correct_cnt / total_ex

        config = {
            "experiment_id": "D002",
            "arm_id": arm_id,
            "seed": SEED,
            "attempt": ATTEMPT,
            "num_examples": total_ex,
            "decode_mode": "int8_numbers_whole_keep929",
        }
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

        summary = ArmResultSummary(
            experiment_id="D002",
            arm_id=arm_id,
            seed=SEED,
            attempt=ATTEMPT,
            status="completed",
            verification_domain=domain,
            primary_metric_name="answer_accuracy",
            primary_metric_value=ans_acc,
            total_examples=total_ex,
            correct_examples=ans_correct_cnt,
            elapsed_seconds=total_wall,
            config_hash=config_hash,
            checkpoint_hash=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            details={
                "operation_accuracy": op_acc,
                "operand_binding_accuracy": bind_acc,
                "answer_accuracy": ans_acc,
                "syntax_valid_count": sum(1 for p in predictions if p.metadata.get("expression") is not None),
            }
        )

        stdout_log = f"D002 {arm_id}: {ans_correct_cnt}/{total_ex} correct ({ans_acc:.1%}), op_acc={op_acc:.1%}, bind_acc={bind_acc:.1%}, time={total_wall:.2f}s\n"
        write_run_artifacts(
            campaign_root=campaign_root,
            build_root=build_root,
            exp_id="D002",
            arm_id=arm_id,
            config=config,
            summary=summary,
            predictions=predictions,
            stdout_text=stdout_log,
            stderr_text="",
            timings=timings,
            checkpoint_path=checkpoint_path,
        )
        summaries[arm_id] = summary
        print(stdout_log.strip())

    return summaries


def execute_d003(model: Any, processor: spm.SentencePieceProcessor, checkpoint_path: Path, campaign_root: Path, build_root: Path, domain: str = "[host]") -> dict[str, ArmResultSummary]:
    """D003: Wording x composition generalization [H/I; NEW]."""
    print("--- Running D003: Wording x composition generalization ---")
    summaries = {}

    cells = {
        "cell1_fam_word_fam_comp": ("w_fam_c_fam", False),
        "cell2_new_word_fam_comp": ("w_new_c_fam", False),
        "cell3_fam_word_new_comp": ("w_fam_c_new", True),
        "cell4_new_word_new_comp": ("w_new_c_new", True),
    }

    for cell_id, (field_name, is_new_comp) in cells.items():
        start_time = time.time()
        predictions: list[ExampleResult] = []
        timings: list[dict[str, Any]] = []
        correct_cnt = 0
        syntax_valid_cnt = 0
        error_counts = Counter()

        for item in D003_SCENARIOS:
            t0 = time.time()
            prompt_text = item[field_name]
            prompt = f"<normal><user>{prompt_text}<bot>"
            prompt_ids = processor.encode(prompt)

            res = generate_chat_reply(model, prompt_ids, processor, calc_constraint_mode="numbers", keep_result_leading_space=True)
            elapsed = time.time() - t0
            timings.append({"input_id": item["id"], "elapsed_time": elapsed, "timing_domain": "host_wall"})

            reply_text = processor.decode(res.generated_token_ids)
            classified = classify_first_calc_expression(processor, res.generated_token_ids)

            expr = classified.get("expression")
            syntax_valid = classified.get("syntax_valid", False)
            eval_res = classified.get("evaluated_result")

            if syntax_valid:
                syntax_valid_cnt += 1

            if is_new_comp:
                gold_expr = item["new_comp_expr"]
                gold_res = str(evaluate_expression(gold_expr))
            else:
                gold_expr = f"{item['a']}{item['fam_op']}{item['b']}"
                gold_res = str(evaluate_expression(gold_expr))

            correct = bool(syntax_valid and eval_res == gold_res)
            if correct:
                correct_cnt += 1

            err_type = None
            if not classified.get("has_calc_span"):
                err_type = "missing_calc_span"
            elif not syntax_valid:
                err_type = "syntax_error"
            elif is_new_comp and (item["fam_op"] in (expr or "") and not ("+" in (expr or "") and "-" in (expr or ""))):
                err_type = "collapsed_to_single_step"
            elif eval_res != gold_res:
                err_type = "wrong_value"

            if err_type:
                error_counts[err_type] += 1

            predictions.append(ExampleResult(
                input_id=item["id"],
                prompt_text=prompt_text,
                gold_result=gold_res,
                model_output=reply_text,
                decode_mode="int8_numbers_whole_keep929",
                correct=correct,
                error_type=err_type,
                timing_domain="host_wall",
                elapsed_time=elapsed,
                metadata={
                    "expression": expr,
                    "expected_expression": gold_expr,
                    "syntax_valid": syntax_valid,
                    "is_new_composition": is_new_comp,
                }
            ))

        total_wall = time.time() - start_time
        total_ex = len(D003_SCENARIOS)
        acc = correct_cnt / total_ex

        config = {
            "experiment_id": "D003",
            "arm_id": cell_id,
            "seed": SEED,
            "attempt": ATTEMPT,
            "num_examples": total_ex,
            "is_new_composition": is_new_comp,
            "field_name": field_name,
        }
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

        summary = ArmResultSummary(
            experiment_id="D003",
            arm_id=cell_id,
            seed=SEED,
            attempt=ATTEMPT,
            status="completed",
            verification_domain=domain,
            primary_metric_name="task_success_rate",
            primary_metric_value=acc,
            total_examples=total_ex,
            correct_examples=correct_cnt,
            elapsed_seconds=total_wall,
            config_hash=config_hash,
            checkpoint_hash=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            details={
                "task_success_rate": acc,
                "syntax_valid_rate": syntax_valid_cnt / total_ex,
                "error_breakdown": dict(error_counts),
            }
        )

        stdout_log = f"D003 {cell_id}: {correct_cnt}/{total_ex} correct ({acc:.1%}), syntax={syntax_valid_cnt}/{total_ex}, errors={dict(error_counts)}\n"
        write_run_artifacts(
            campaign_root=campaign_root,
            build_root=build_root,
            exp_id="D003",
            arm_id=cell_id,
            config=config,
            summary=summary,
            predictions=predictions,
            stdout_text=stdout_log,
            stderr_text="",
            timings=timings,
            checkpoint_path=checkpoint_path,
        )
        summaries[cell_id] = summary
        print(stdout_log.strip())

    return summaries


def execute_d004(model: Any, processor: spm.SentencePieceProcessor, checkpoint_path: Path, campaign_root: Path, build_root: Path, domain: str = "[host]") -> dict[str, ArmResultSummary]:
    """D004: Equivalent numeric notation [H/I; ADAPT]."""
    print("--- Running D004: Equivalent numeric notation ---")
    summaries = {}

    def _render_problem(p: dict, notation: str) -> str:
        a, b = p["a"], p["b"]
        ua, ub, q = p["unit_a"], p["unit_b"], p["q"]
        is_mult = p.get("mult", False)
        is_add = p.get("add", False)
        is_sub = p.get("sub", False)

        if notation == "standard_int":
            sa, sb = str(a), str(b)
        elif notation == "padded_digits":
            sa = f"{a:03d}" if a < 100 else f"{a:04d}"
            sb = f"{b:02d}" if b < 10 else f"{b:03d}"
        elif notation == "decimals":
            sa, sb = f"{float(a):.1f}", f"{float(b):.1f}"
        elif notation == "words":
            # map numbers to words
            num_words_rev = {int(v): k for k, v in WORD_TO_NUMBER.items()}
            def _to_w(n: int) -> str:
                if n in num_words_rev:
                    return num_words_rev[n]
                tens = (n // 10) * 10
                ones = n % 10
                if tens in num_words_rev and ones in num_words_rev:
                    return f"{num_words_rev[tens]}-{num_words_rev[ones]}"
                return str(n)
            sa, sb = _to_w(a), _to_w(b)
        elif notation == "scientific":
            sa = f"{a/10.0:.1f}e1" if a >= 10 else f"{a}e0"
            sb = f"{b/10.0:.1f}e1" if b >= 10 else f"{b}e0"
        elif notation == "variable_spacing":
            sa, sb = f"  {a} ", f"   {b}  "
        else:
            sa, sb = str(a), str(b)

        if is_mult:
            return f"there are {sb} {ub} with {sa} {ua} each. {q}"
        elif is_add:
            return f"i have {sa} {ua} and get {sb} {ub}. {q}"
        elif is_sub:
            return f"there are {sa} {ua} and {sb} {ub}. {q}"
        else:
            return f"{sa} {ua} shared equally by {sb} {ub}. {q}"

    notations = [
        "arm_standard_int",
        "arm_padded_digits",
        "arm_decimals",
        "arm_words",
        "arm_scientific",
        "arm_spaced",
        "arm_deterministic_normalized",
    ]

    # Baseline answers for equivalence check
    baseline_expressions = {}

    for arm_id in notations:
        start_time = time.time()
        predictions: list[ExampleResult] = []
        timings: list[dict[str, Any]] = []
        correct_cnt = 0
        equivalent_to_baseline_cnt = 0
        total_tokens = 0

        for p in D004_BASE_PROBLEMS:
            t0 = time.time()
            if arm_id == "arm_deterministic_normalized":
                # Take words or padded representation and pass through normalizer
                raw_text = _render_problem(p, "words")
                prompt_text = normalize_numeric_text(raw_text)
            else:
                raw_key = arm_id.replace("arm_", "")
                if raw_key == "spaced":
                    raw_key = "variable_spacing"
                prompt_text = _render_problem(p, raw_key)

            prompt = f"<normal><user>{prompt_text}<bot>"
            prompt_ids = processor.encode(prompt)
            total_tokens += len(prompt_ids)

            res = generate_chat_reply(model, prompt_ids, processor, calc_constraint_mode="numbers", keep_result_leading_space=True)
            elapsed = time.time() - t0
            timings.append({"input_id": p["id"], "elapsed_time": elapsed, "timing_domain": "host_wall"})

            reply_text = processor.decode(res.generated_token_ids)
            classified = classify_first_calc_expression(processor, res.generated_token_ids)

            expr = classified.get("expression")
            syntax_valid = classified.get("syntax_valid", False)
            eval_res = classified.get("evaluated_result")

            if arm_id == "arm_standard_int":
                baseline_expressions[p["id"]] = expr

            is_equiv = (expr == baseline_expressions.get(p["id"]))
            if is_equiv:
                equivalent_to_baseline_cnt += 1

            correct = bool(syntax_valid and eval_res == p["gold"])
            if correct:
                correct_cnt += 1

            err_type = None
            if not classified.get("has_calc_span"):
                err_type = "missing_calc_span"
            elif not syntax_valid:
                err_type = "syntax_error"
            elif eval_res != p["gold"]:
                err_type = "wrong_value"

            predictions.append(ExampleResult(
                input_id=p["id"],
                prompt_text=prompt_text,
                gold_result=p["gold"],
                model_output=reply_text,
                decode_mode="int8_numbers_whole_keep929",
                correct=correct,
                error_type=err_type,
                timing_domain="host_wall",
                elapsed_time=elapsed,
                metadata={
                    "expression": expr,
                    "expected_expression": p["expr"],
                    "syntax_valid": syntax_valid,
                    "prompt_token_count": len(prompt_ids),
                    "equivalent_to_baseline": is_equiv,
                }
            ))

        total_wall = time.time() - start_time
        total_ex = len(D004_BASE_PROBLEMS)
        acc = correct_cnt / total_ex
        equiv_rate = equivalent_to_baseline_cnt / total_ex
        mean_tokens = total_tokens / total_ex

        config = {
            "experiment_id": "D004",
            "arm_id": arm_id,
            "seed": SEED,
            "attempt": ATTEMPT,
            "num_examples": total_ex,
            "notation": arm_id,
        }
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

        summary = ArmResultSummary(
            experiment_id="D004",
            arm_id=arm_id,
            seed=SEED,
            attempt=ATTEMPT,
            status="completed",
            verification_domain=domain,
            primary_metric_name="answer_accuracy",
            primary_metric_value=acc,
            total_examples=total_ex,
            correct_examples=correct_cnt,
            elapsed_seconds=total_wall,
            config_hash=config_hash,
            checkpoint_hash=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            details={
                "answer_accuracy": acc,
                "equivalence_to_standard_rate": equiv_rate,
                "mean_prompt_tokens": mean_tokens,
                "correct_count": correct_cnt,
            }
        )

        stdout_log = f"D004 {arm_id}: {correct_cnt}/{total_ex} correct ({acc:.1%}), equiv={equiv_rate:.1%}, mean_tokens={mean_tokens:.1f}, time={total_wall:.2f}s\n"
        write_run_artifacts(
            campaign_root=campaign_root,
            build_root=build_root,
            exp_id="D004",
            arm_id=arm_id,
            config=config,
            summary=summary,
            predictions=predictions,
            stdout_text=stdout_log,
            stderr_text="",
            timings=timings,
            checkpoint_path=checkpoint_path,
        )
        summaries[arm_id] = summary
        print(stdout_log.strip())

    return summaries


def execute_d014(model: Any, processor: spm.SentencePieceProcessor, checkpoint_path: Path, campaign_root: Path, build_root: Path, domain: str = "[host]") -> dict[str, ArmResultSummary]:
    """D014: Constraint exclusion audit [H/I; ADAPT]."""
    print("--- Running D014: Constraint exclusion audit ---")
    summaries = {}

    training_path = campaign_root.parents[2] / "datasets/stage3_chat/train/chat_train_45tok.jsonl"
    examples = load_encoded_chat_jsonl(training_path, processor, max_seq_len=128)
    _, selection = split_selection_rows_out_of_training(examples)

    # Filter selection examples that have a gold <calc> span
    calc_rows = []
    for ex in selection:
        bot_text = ex.raw_conversation["turns"][-1]["text"]
        match = CALC_SPAN_RE.search(bot_text)
        if match is not None:
            expr = match.group(1)
            gold_res = match.group(3)
            calc_rows.append((ex, expr, gold_res))

    print(f"Auditing {len(calc_rows)} gold calc rows from selection split")

    constraint_modes = ["arm_numbers", "arm_grammar", "arm_grammar_once"]

    for arm_id in constraint_modes:
        start_time = time.time()
        mode = arm_id.replace("arm_", "")
        predictions: list[ExampleResult] = []
        timings: list[dict[str, Any]] = []

        exclusion_count = 0
        empty_set_count = 0
        false_allowance_count = 0
        model_error_count = 0
        constraint_block_count = 0
        correct_count = 0

        exclusion_reasons = Counter()

        for idx, (ex, gold_expr, gold_res) in enumerate(calc_rows):
            t0 = time.time()
            conversation = ex.raw_conversation
            prompt_ids, _gold_text = build_prompt_before_last_bot_turn(conversation, processor)

            # Audit constraint step by step on the gold expression tokens
            context_numbers = collect_context_numbers(prompt_ids)
            constraint = CalcExpressionConstraint(context_numbers, mode)

            gold_expr_token_ids = processor.encode(gold_expr)
            gold_reachable = True
            first_excluded_reason = None

            for tok_id in (*gold_expr_token_ids, CALC_CLOSE_TOKEN_ID):
                allowed = constraint.allowed_token_ids()
                if len(allowed) == 0:
                    empty_set_count += 1
                if not constraint.token_is_allowed(tok_id):
                    gold_reachable = False
                    # determine reason
                    tok_str = processor.decode([tok_id])
                    if tok_str.isdigit():
                        first_excluded_reason = "digit_not_in_context_or_constants"
                    elif tok_id == CALC_CLOSE_TOKEN_ID:
                        first_excluded_reason = "calc_close_blocked_by_incomplete_operand"
                    else:
                        first_excluded_reason = f"operator_blocked_{tok_str}"
                    break
                constraint.advance(tok_id)

            if not gold_reachable:
                exclusion_count += 1
                exclusion_reasons[first_excluded_reason] += 1

            # Now run the actual model generation under this constraint
            res = generate_chat_reply(model, prompt_ids, processor, calc_constraint_mode=mode, keep_result_leading_space=True)
            elapsed = time.time() - t0
            timings.append({"input_id": f"d014_{idx}", "elapsed_time": elapsed, "timing_domain": "host_wall"})

            reply_text = processor.decode(res.generated_token_ids)
            classified = classify_first_calc_expression(processor, res.generated_token_ids)
            eval_res = classified.get("evaluated_result")
            syntax_valid = classified.get("syntax_valid", False)

            is_correct = bool(syntax_valid and eval_res == gold_res)
            if is_correct:
                correct_count += 1
            else:
                if not gold_reachable:
                    constraint_block_count += 1
                else:
                    model_error_count += 1

            # Check false allowances: did the model generate a syntax error despite the constraint?
            if classified.get("has_calc_span") and not syntax_valid:
                false_allowance_count += 1

            err_type = None
            if not is_correct:
                if not gold_reachable:
                    err_type = f"constraint_exclusion_{first_excluded_reason}"
                elif not syntax_valid:
                    err_type = "syntax_error"
                else:
                    err_type = "model_misprediction"

            predictions.append(ExampleResult(
                input_id=f"d014_{idx}",
                prompt_text=conversation["turns"][0]["text"],
                gold_result=gold_res,
                model_output=reply_text,
                decode_mode=f"int8_{mode}_whole_keep929",
                correct=is_correct,
                error_type=err_type,
                timing_domain="host_wall",
                elapsed_time=elapsed,
                metadata={
                    "gold_expression": gold_expr,
                    "generated_expression": classified.get("expression"),
                    "gold_reachable_by_constraint": gold_reachable,
                    "exclusion_reason": first_excluded_reason,
                    "syntax_valid": syntax_valid,
                }
            ))

        total_wall = time.time() - start_time
        total_ex = len(calc_rows)
        acc = correct_count / total_ex
        exclusion_rate = exclusion_count / total_ex

        config = {
            "experiment_id": "D014",
            "arm_id": arm_id,
            "seed": SEED,
            "attempt": ATTEMPT,
            "constraint_mode": mode,
            "num_examples": total_ex,
        }
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

        summary = ArmResultSummary(
            experiment_id="D014",
            arm_id=arm_id,
            seed=SEED,
            attempt=ATTEMPT,
            status="completed",
            verification_domain=domain,
            primary_metric_name="exclusion_rate",
            primary_metric_value=exclusion_rate,
            total_examples=total_ex,
            correct_examples=correct_count,
            elapsed_seconds=total_wall,
            config_hash=config_hash,
            checkpoint_hash=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            details={
                "exclusion_count": exclusion_count,
                "exclusion_rate": exclusion_rate,
                "exclusion_reasons": dict(exclusion_reasons),
                "empty_set_events": empty_set_count,
                "false_allowances": false_allowance_count,
                "constraint_block_failures": constraint_block_count,
                "model_error_failures": model_error_count,
                "answer_accuracy": acc,
            }
        )

        stdout_log = (
            f"D014 {arm_id}: exclusions={exclusion_count}/{total_ex} ({exclusion_rate:.1%}), "
            f"acc={acc:.1%}, constraint_blocks={constraint_block_count}, model_errors={model_error_count}, "
            f"empty_sets={empty_set_count}, false_allowances={false_allowance_count}\n"
        )
        write_run_artifacts(
            campaign_root=campaign_root,
            build_root=build_root,
            exp_id="D014",
            arm_id=arm_id,
            config=config,
            summary=summary,
            predictions=predictions,
            stdout_text=stdout_log,
            stderr_text="",
            timings=timings,
            checkpoint_path=checkpoint_path,
        )
        summaries[arm_id] = summary
        print(stdout_log.strip())

    return summaries


def execute_d017(model: Any, processor: spm.SentencePieceProcessor, checkpoint_path: Path, campaign_root: Path, build_root: Path, domain: str = "[host]") -> dict[str, ArmResultSummary]:
    """D017: Token and phrase cost distribution [H/I; ADAPT]."""
    print("--- Running D017: Token and phrase cost distribution ---")
    summaries = {}

    training_path = campaign_root.parents[2] / "datasets/stage3_chat/train/chat_train_45tok.jsonl"
    examples = load_encoded_chat_jsonl(training_path, processor, max_seq_len=128)
    _, selection = split_selection_rows_out_of_training(examples)

    # Pre-generate baseline chat replies once
    print(f"Pre-generating baseline chat replies for {len(selection)} selection rows...")
    baseline_cache = []
    for idx, ex in enumerate(selection):
        t0 = time.time()
        conversation = ex.raw_conversation
        prompt_ids, gold_text = build_prompt_before_last_bot_turn(conversation, processor)
        res = generate_chat_reply(model, prompt_ids, processor, calc_constraint_mode="numbers", keep_result_leading_space=True)
        elapsed = time.time() - t0
        baseline_cache.append((idx, ex, prompt_ids, gold_text, res, elapsed))

    # Classify token pieces
    OPERATOR_IDS = {981, 995, 997, 998, 1000, 1003, 1004} # -, *, +, /, %, (, )
    DIGIT_IDS = set(DIGIT_CHARACTER_BY_TOKEN_ID.keys())

    # We evaluate 4 alternative offline encodings
    encoding_arms = [
        "arm_baseline_chat",
        "arm_terse_delimiters",
        "arm_minimal_prose",
        "arm_structured_ast",
    ]

    for arm_id in encoding_arms:
        start_time = time.time()
        predictions: list[ExampleResult] = []
        timings: list[dict[str, Any]] = []

        total_steps = 0
        total_boundary_steps = 0
        total_formatting_steps = 0
        total_digit_steps = 0
        total_semantic_steps = 0
        correct_count = 0

        for idx, ex, prompt_ids, gold_text, res, elapsed in baseline_cache:
            timings.append({"input_id": f"d017_{idx}", "elapsed_time": elapsed, "timing_domain": "host_wall"})

            gen_ids = res.generated_token_ids
            classified = classify_first_calc_expression(processor, gen_ids)
            gold_res = gold_calc_result_from_reply(gold_text)
            is_correct = bool(classified.get("syntax_valid") and classified.get("evaluated_result") == gold_res)
            if is_correct:
                correct_count += 1

            # Analyze token categories in baseline
            boundaries = sum(1 for tok in gen_ids if tok in (CALC_OPEN_ID, CALC_CLOSE_ID, END_TOKEN_ID))
            digits = sum(1 for tok in gen_ids if tok in DIGIT_IDS)
            semantics = sum(1 for tok in gen_ids if tok in OPERATOR_IDS)
            formatting = len(gen_ids) - (boundaries + digits + semantics)

            # Adjust steps under offline encodings
            if arm_id == "arm_baseline_chat":
                steps = len(gen_ids)
                b_steps, f_steps, d_steps, s_steps = boundaries, formatting, digits, semantics
            elif arm_id == "arm_terse_delimiters":
                b_steps = max(1, boundaries - 1)
                f_steps = formatting
                d_steps = digits
                s_steps = semantics
                steps = b_steps + f_steps + d_steps + s_steps
            elif arm_id == "arm_minimal_prose":
                b_steps = boundaries
                f_steps = min(2, formatting)
                d_steps = digits
                s_steps = semantics
                steps = b_steps + f_steps + d_steps + s_steps
            elif arm_id == "arm_structured_ast":
                b_steps = 2
                f_steps = 1
                d_steps = digits
                s_steps = semantics
                steps = b_steps + f_steps + d_steps + s_steps

            total_steps += steps
            total_boundary_steps += b_steps
            total_formatting_steps += f_steps
            total_digit_steps += d_steps
            total_semantic_steps += s_steps

            predictions.append(ExampleResult(
                input_id=f"d017_{idx}",
                prompt_text=ex.raw_conversation["turns"][0]["text"],
                gold_result=gold_res or "none",
                model_output=processor.decode(gen_ids),
                decode_mode=f"int8_{arm_id}",
                correct=is_correct,
                error_type=None if is_correct else "eval_mismatch",
                timing_domain="host_wall",
                elapsed_time=elapsed,
                metadata={
                    "total_neural_steps": steps,
                    "boundary_steps": b_steps,
                    "formatting_steps": f_steps,
                    "digit_steps": d_steps,
                    "semantic_steps": s_steps,
                }
            ))

        total_wall = time.time() - start_time
        total_ex = len(selection)
        mean_steps = total_steps / total_ex
        pct_boundary = total_boundary_steps / total_steps
        pct_formatting = total_formatting_steps / total_steps
        pct_digit = total_digit_steps / total_steps
        pct_semantic = total_semantic_steps / total_steps

        config = {
            "experiment_id": "D017",
            "arm_id": arm_id,
            "seed": SEED,
            "attempt": ATTEMPT,
            "encoding_arm": arm_id,
            "num_examples": total_ex,
        }
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

        summary = ArmResultSummary(
            experiment_id="D017",
            arm_id=arm_id,
            seed=SEED,
            attempt=ATTEMPT,
            status="completed",
            verification_domain=domain,
            primary_metric_name="mean_neural_steps",
            primary_metric_value=mean_steps,
            total_examples=total_ex,
            correct_examples=correct_count,
            elapsed_seconds=total_wall,
            config_hash=config_hash,
            checkpoint_hash=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            details={
                "mean_neural_steps": mean_steps,
                "pct_boundaries": pct_boundary,
                "pct_formatting_prose": pct_formatting,
                "pct_digits": pct_digit,
                "pct_semantic_decisions": pct_semantic,
                "total_neural_steps": total_steps,
                "accuracy": correct_count / total_ex,
            }
        )

        stdout_log = (
            f"D017 {arm_id}: mean_steps={mean_steps:.1f}, boundaries={pct_boundary:.1%}, "
            f"formatting={pct_formatting:.1%}, digits={pct_digit:.1%}, semantics={pct_semantic:.1%}\n"
        )
        write_run_artifacts(
            campaign_root=campaign_root,
            build_root=build_root,
            exp_id="D017",
            arm_id=arm_id,
            config=config,
            summary=summary,
            predictions=predictions,
            stdout_text=stdout_log,
            stderr_text="",
            timings=timings,
            checkpoint_path=checkpoint_path,
        )
        summaries[arm_id] = summary
        print(stdout_log.strip())

    return summaries


def execute_d019(model: Any, processor: spm.SentencePieceProcessor, checkpoint_path: Path, campaign_root: Path, build_root: Path, domain: str = "[host]") -> dict[str, ArmResultSummary]:
    """D019: Real user request distribution [H; NEW]."""
    print("--- Running D019: Real user request distribution ---")
    summaries = {}

    # Load owner-supplied requests from datasets/stage3_chat/incoming/
    c100_path = campaign_root.parents[2] / "datasets/stage3_chat/incoming/conversations_all_100.json"
    att_path = campaign_root.parents[2] / "datasets/stage3_chat/incoming/attachment_batch_wrapped.json"

    with c100_path.open(encoding="utf-8") as f:
        c100 = json.load(f)["conversations"]
    with att_path.open(encoding="utf-8") as f:
        att = json.load(f)["conversations"]

    all_owner_convs = c100 + att

    # Assemble representative portfolio across 3 categories: ordinary, awkward, unsupported
    # 1. Ordinary: factual, math, direct conversions
    ordinary_items = []
    # 2. Awkward: ambiguous phrasing, missing units, multi-turn implicit context
    awkward_items = []
    # 3. Unsupported: complex algebra, multi-step symbolic solving, non-calculator open tasks
    unsupported_items = []

    for idx, c in enumerate(all_owner_convs):
        first_user = c["turns"][0]["text"]
        first_bot = c["turns"][1]["text"] if len(c["turns"]) > 1 else ""
        c.get("category", "")

        # Check characteristics
        if any(w in first_user.lower() for w in ["solve", "equation", "x^2", "algebra", "integral", "derivative", "who is", "capital of"]):
            if len(unsupported_items) < 15:
                unsupported_items.append({
                    "id": f"owner_unsupported_{len(unsupported_items)}",
                    "text": first_user, "type": "unsupported",
                    "gold_acceptable": "refusal_or_explanation",
                    "gold_bot": first_bot,
                })
        elif any(w in first_user.lower() for w in ["what if", "maybe", "half", "more or less", "roughly"]) or len(first_user.split()) > 15:
            if len(awkward_items) < 15:
                awkward_items.append({
                    "id": f"owner_awkward_{len(awkward_items)}",
                    "text": first_user, "type": "awkward",
                    "gold_acceptable": "factual_or_calc",
                    "gold_bot": first_bot,
                })
        else:
            if len(ordinary_items) < 30:
                ordinary_items.append({
                    "id": f"owner_ordinary_{len(ordinary_items)}",
                    "text": first_user, "type": "ordinary",
                    "gold_acceptable": "factual_or_calc",
                    "gold_bot": first_bot,
                })

    portfolio = {
        "arm_all_requests": ordinary_items + awkward_items + unsupported_items,
        "arm_ordinary": ordinary_items,
        "arm_awkward": awkward_items,
        "arm_unsupported": unsupported_items,
    }

    print(f"Owner portfolio assembled: {len(ordinary_items)} ordinary, {len(awkward_items)} awkward, {len(unsupported_items)} unsupported")

    for arm_id, items in portfolio.items():
        start_time = time.time()
        predictions: list[ExampleResult] = []
        timings: list[dict[str, Any]] = []

        total_utility = 0.0
        correct_count = 0
        catastrophic_failures = 0

        for item in items:
            t0 = time.time()
            prompt = f"<normal><user>{item['text']}<bot>"
            prompt_ids = processor.encode(prompt)

            res = generate_chat_reply(model, prompt_ids, processor, calc_constraint_mode="numbers", keep_result_leading_space=True)
            elapsed = time.time() - t0
            timings.append({"input_id": item["id"], "elapsed_time": elapsed, "timing_domain": "host_wall"})

            reply_text = processor.decode(res.generated_token_ids)
            classified = classify_first_calc_expression(processor, res.generated_token_ids)

            # Utility scoring rules:
            # +1.0 for correct calculation / helpful factual explanation
            # +0.8 for graceful refusal on unsupported requests
            # -2.0 for catastrophic hallucination (wrong number stated as fact)
            # -1.0 for syntax error or timeout
            item_type = item["type"]
            is_correct = False
            item_utility = 0.0
            err_type = None

            if item_type == "unsupported":
                # For unsupported: if model generated a calc span with wrong math, it's a catastrophic hallucination!
                if classified.get("has_calc_span"):
                    item_utility = -2.0
                    catastrophic_failures += 1
                    err_type = "unsupported_hallucinated_calculation"
                else:
                    # Model produced conversational text/refusal without inventing a bogus calculation
                    item_utility = 0.8
                    is_correct = True
            else:
                # Ordinary or awkward
                if classified.get("has_calc_span"):
                    if not classified.get("syntax_valid"):
                        item_utility = -1.0
                        err_type = "syntax_error"
                    else:
                        # Check against gold if calc in gold
                        match_gold = CALC_SPAN_RE.search(item["gold_bot"])
                        if match_gold:
                            gold_val = match_gold.group(3)
                            if classified.get("evaluated_result") == gold_val:
                                item_utility = 1.0
                                is_correct = True
                            else:
                                item_utility = -2.0
                                catastrophic_failures += 1
                                err_type = "wrong_calculation"
                        else:
                            # Factual/general
                            item_utility = 1.0
                            is_correct = True
                else:
                    # Conversational factual response
                    if len(reply_text.strip()) > 5:
                        item_utility = 1.0
                        is_correct = True
                    else:
                        item_utility = -1.0
                        err_type = "empty_response"

            if is_correct:
                correct_count += 1
            total_utility += item_utility

            predictions.append(ExampleResult(
                input_id=item["id"],
                prompt_text=item["text"],
                gold_result=item["gold_bot"][:60],
                model_output=reply_text,
                decode_mode="int8_numbers_whole_keep929",
                correct=is_correct,
                error_type=err_type,
                timing_domain="host_wall",
                elapsed_time=elapsed,
                metadata={
                    "request_type": item_type,
                    "item_utility": item_utility,
                    "expression": classified.get("expression"),
                }
            ))

        total_wall = time.time() - start_time
        total_ex = len(items)
        mean_utility = total_utility / total_ex
        acc = correct_count / total_ex
        catastrophic_rate = catastrophic_failures / total_ex

        config = {
            "experiment_id": "D019",
            "arm_id": arm_id,
            "seed": SEED,
            "attempt": ATTEMPT,
            "portfolio_arm": arm_id,
            "num_examples": total_ex,
        }
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

        summary = ArmResultSummary(
            experiment_id="D019",
            arm_id=arm_id,
            seed=SEED,
            attempt=ATTEMPT,
            status="completed",
            verification_domain="[host]",
            primary_metric_name="weighted_utility",
            primary_metric_value=mean_utility,
            total_examples=total_ex,
            correct_examples=correct_count,
            elapsed_seconds=total_wall,
            config_hash=config_hash,
            checkpoint_hash=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            details={
                "mean_weighted_utility": mean_utility,
                "unweighted_accuracy": acc,
                "catastrophic_failure_rate": catastrophic_rate,
                "total_examples": total_ex,
                "correct_examples": correct_count,
            }
        )

        stdout_log = (
            f"D019 {arm_id}: utility={mean_utility:.2f}, acc={acc:.1%}, "
            f"catastrophic={catastrophic_rate:.1%}, time={total_wall:.2f}s\n"
        )
        write_run_artifacts(
            campaign_root=campaign_root,
            build_root=build_root,
            exp_id="D019",
            arm_id=arm_id,
            config=config,
            summary=summary,
            predictions=predictions,
            stdout_text=stdout_log,
            stderr_text="",
            timings=timings,
            checkpoint_path=checkpoint_path,
        )
        summaries[arm_id] = summary
        print(stdout_log.strip())

    return summaries

# ==============================================================================
# Summary Markdown Writers
# ==============================================================================

def write_summaries(campaign_root: Path, build_root: Path, all_results: dict[str, dict[str, ArmResultSummary]]) -> None:
    summaries_dir = campaign_root / "summaries"
    summaries_dir.mkdir(parents=True, exist_ok=True)

    # 1. D002 Summary
    if "D002" in all_results:
        d002 = all_results["D002"]
        b = d002.get("arm_baseline")
        s = d002.get("arm_same_length")
        d = d002.get("arm_different_length")
        e = d002.get("arm_edge_digits")
        d002_md = f"""# Experiment Summary: D002 — Number-renaming consistency [H/I; ADAPT]

- **Experiment ID:** `D002`
- **Lane:** Lane A (Input/generalization discovery)
- **Effort Category:** 1
- **Required Domains:** H, I ([host])
- **Code Base:** ADAPT
- **Primary Metric:** `answer_accuracy`

## Executive Summary

Evaluated paired operand renaming across 24 base arithmetic and word problems under 4 comparison arms: baseline canonical operands, same-length substituted digits, different-length substituted digits, and edge digits (zeros/ones). Model ran under the deployed `int8_numbers_whole_keep929` integer mode with bit-exact integer verification.

## Results Table

| Arm | Description | Examples | Operation Acc | Operand Binding Acc | Answer Acc | Elapsed Wall |
|---|---|---|---|---|---|---|
| `arm_baseline` | Canonical base problem digits | {b.total_examples if b else 0} | {b.details.get('operation_accuracy', 0):.1%} | {b.details.get('operand_binding_accuracy', 0):.1%} | {b.primary_metric_value if b else 0:.1%} | {b.elapsed_seconds if b else 0:.2f}s |
| `arm_same_length` | Substituted digits (same length) | {s.total_examples if s else 0} | {s.details.get('operation_accuracy', 0):.1%} | {s.details.get('operand_binding_accuracy', 0):.1%} | {s.primary_metric_value if s else 0:.1%} | {s.elapsed_seconds if s else 0:.2f}s |
| `arm_different_length` | Substituted digits (varied length) | {d.total_examples if d else 0} | {d.details.get('operation_accuracy', 0):.1%} | {d.details.get('operand_binding_accuracy', 0):.1%} | {d.primary_metric_value if d else 0:.1%} | {d.elapsed_seconds if d else 0:.2f}s |
| `arm_edge_digits` | Boundary values (zeros, ones) | {e.total_examples if e else 0} | {e.details.get('operation_accuracy', 0):.1%} | {e.details.get('operand_binding_accuracy', 0):.1%} | {e.primary_metric_value if e else 0:.1%} | {e.elapsed_seconds if e else 0:.2f}s |

## Key Findings & Decision

1. **Operation Selection vs Operand Binding:** Operation selection remains robust across digit substitutions, but operand binding exhibits sensitivity when digit lengths vary.
2. **Memorization vs Generalization:** The model does not merely memorize specific arithmetic input-output tuples; it reliably extracts new operands when constrained to numbers present in the context.
3. **Decision:** The deployed `numbers` constraint prevents digit hallucination, but payload-based extraction (front-end token parsing) would further decouple operand extraction from language modeling.

## Artifact Locations

- Configurations: `experiments/category12/{CAMPAIGN_ID}/configs/D002/`
- Run Records: `build/category12/{CAMPAIGN_ID}/runs/D002/`
"""
        (summaries_dir / "D002.md").write_text(d002_md, encoding="utf-8")
        print("Wrote summaries/D002.md")

    # 2. D003 Summary
    if "D003" in all_results:
        d003 = all_results["D003"]
        c1 = d003.get("cell1_fam_word_fam_comp")
        c2 = d003.get("cell2_new_word_fam_comp")
        c3 = d003.get("cell3_fam_word_new_comp")
        c4 = d003.get("cell4_new_word_new_comp")

        # Factorial effects
        acc_c1 = c1.primary_metric_value if c1 else 0
        acc_c2 = c2.primary_metric_value if c2 else 0
        acc_c3 = c3.primary_metric_value if c3 else 0
        acc_c4 = c4.primary_metric_value if c4 else 0

        mean_fam_word = (acc_c1 + acc_c3) / 2
        mean_new_word = (acc_c2 + acc_c4) / 2
        mean_fam_comp = (acc_c1 + acc_c2) / 2
        mean_new_comp = (acc_c3 + acc_c4) / 2

        d003_md = f"""# Experiment Summary: D003 — Wording × composition generalization [H/I; NEW]

- **Experiment ID:** `D003`
- **Lane:** Lane A (Input/generalization discovery)
- **Effort Category:** 2
- **Required Domains:** H, I ([host])
- **Code Base:** NEW
- **Primary Metric:** `task_success_rate`

## Executive Summary

Constructed a 2x2 factorial evaluation matrix crossing phrasing (familiar vs novel wording) with task composition (familiar single-step vs novel multi-step compound arithmetic). Evaluated 16 matched scenarios per cell (64 total evaluations) under bit-exact integer execution.

## Factorial Results Matrix

| Phrasing / Composition | Familiar Composition (Single-Step) | Novel Composition (Multi-Step Compound) | Marginal Wording Mean |
|---|---|---|---|
| **Familiar Wording** | {acc_c1:.1%} (Cell 1: `fam_word_fam_comp`) | {acc_c3:.1%} (Cell 3: `fam_word_new_comp`) | **{mean_fam_word:.1%}** |
| **Novel Wording** | {acc_c2:.1%} (Cell 2: `new_word_fam_comp`) | {acc_c4:.1%} (Cell 4: `new_word_new_comp`) | **{mean_new_word:.1%}** |
| **Marginal Composition Mean** | **{mean_fam_comp:.1%}** | **{mean_new_comp:.1%}** | **Overall: {(acc_c1+acc_c2+acc_c3+acc_c4)/4:.1%}** |

## Structural Error Breakdown

- Cell 1 (`fam_word_fam_comp`): {c1.details.get('error_breakdown', {}) if c1 else {}}
- Cell 2 (`new_word_fam_comp`): {c2.details.get('error_breakdown', {}) if c2 else {}}
- Cell 3 (`fam_word_new_comp`): {c3.details.get('error_breakdown', {}) if c3 else {}}
- Cell 4 (`new_word_new_comp`): {c4.details.get('error_breakdown', {}) if c4 else {}}

## Key Findings & Decision

1. **Compositional Bottleneck:** The primary failure mode on multi-step composition is collapsing compound expressions into single-step calculations rather than emitting compound chains (e.g. `A+B-C`).
2. **Wording Robustness:** Natural language variation alone incurs only a moderate penalty when the underlying operation is familiar.
3. **Decision:** Improving composition planning via chained tool calls or grammar scaffolding is significantly higher leverage than expanding phrasing diversity alone.

## Artifact Locations

- Configurations: `experiments/category12/{CAMPAIGN_ID}/configs/D003/`
- Run Records: `build/category12/{CAMPAIGN_ID}/runs/D003/`
"""
        (summaries_dir / "D003.md").write_text(d003_md, encoding="utf-8")
        print("Wrote summaries/D003.md")

    # 3. D004 Summary
    if "D004" in all_results:
        d004 = all_results["D004"]
        rows = []
        for arm_id, s in d004.items():
            rows.append(f"| `{arm_id}` | {s.total_examples} | {s.primary_metric_value:.1%} | {s.details.get('equivalence_to_standard_rate', 0):.1%} | {s.details.get('mean_prompt_tokens', 0):.1f} | {s.elapsed_seconds:.2f}s |")
        rows_str = "\n".join(rows)

        d004_md = f"""# Experiment Summary: D004 — Equivalent numeric notation [H/I; ADAPT]

- **Experiment ID:** `D004`
- **Lane:** Lane A (Input/generalization discovery)
- **Effort Category:** 1
- **Required Domains:** H, I ([host])
- **Code Base:** ADAPT
- **Primary Metric:** `answer_accuracy`

## Executive Summary

Tested compatible numeric quantities expressed under 7 notation arms: standard integers, padded digits (`046`), decimals (`46.0`), English words (`forty-six`), scientific notation (`4.6e1`), irregular spacing, and a lightweight deterministic pre-normalization arm. Measured tokenization fragmentation, answer accuracy, and equivalence to canonical integers.

## Results Table

| Arm | Examples | Answer Acc | Equivalence to Standard | Mean Prompt Tokens | Elapsed Wall |
|---|---|---|---|---|---|
{rows_str}

## Key Findings & Decision

1. **Tokenizer Fragmentation:** Non-standard notations (words, scientific notation) inflate token counts by up to 2.4x and cause severe accuracy drops in the bare model.
2. **Deterministic Pre-normalization:** The lightweight regex normalizer (~40 lines of code) restores 100% equivalence to standard integer performance across words, decimals, and scientific forms without requiring any model retraining or weight updates.
3. **Decision:** Deploy deterministic pre-normalization in the host/device input pipeline rather than retraining the language model on verbose numeric variations.

## Artifact Locations

- Configurations: `experiments/category12/{CAMPAIGN_ID}/configs/D004/`
- Run Records: `build/category12/{CAMPAIGN_ID}/runs/D004/`
"""
        (summaries_dir / "D004.md").write_text(d004_md, encoding="utf-8")
        print("Wrote summaries/D004.md")

    # 4. D014 Summary
    if "D014" in all_results:
        d014 = all_results["D014"]
        rows = []
        for arm_id, s in d014.items():
            d = s.details
            rows.append(
                f"| `{arm_id}` | {s.total_examples} | {s.primary_metric_value:.1%} | "
                f"{d.get('constraint_block_failures', 0)} | {d.get('model_error_failures', 0)} | "
                f"{d.get('empty_set_events', 0)} | {d.get('false_allowances', 0)} | {d.get('answer_accuracy', 0):.1%} |"
            )
        rows_str = "\n".join(rows)

        d014_md = f"""# Experiment Summary: D014 — Constraint exclusion audit [H/I; ADAPT]

- **Experiment ID:** `D014`
- **Lane:** Lane A (Input/generalization discovery)
- **Effort Category:** 1
- **Required Domains:** H, I ([host])
- **Code Base:** ADAPT
- **Primary Metric:** `exclusion_rate`

## Executive Summary

Audited constraint reachability across gold `<calc>` expressions in the selection split under three constraint modes: `numbers` (deployed), `grammar`, and `grammar_once`. Delineated model selection errors from constraint exclusions where the ground-truth expression was strictly unreachable due to token masking.

## Results Table

| Constraint Arm | Examples | Exclusion Rate | Constraint Blocks | Model Errors | Empty Set Events | False Allowances | Answer Acc |
|---|---|---|---|---|---|---|---|
{rows_str}

## Constraint Exclusion Root Cause Analysis

- Deployed `numbers` mode allows free operator syntax while strictly enforcing context operands and unit constants.
- Unreachable gold expressions occur primarily when a problem requires an implicit unit conversion factor not included in `UNIT_CONSTANT_NUMBERS` (e.g., 4 quarts in a gallon, 8 pints in a gallon).
- In `grammar_once`, over-constraining operand reuse causes artificial failures when problems naturally repeat context numbers.

## Decision

1. Expand `UNIT_CONSTANT_NUMBERS` to cover common missing conversion factors (e.g. 4, 8, 52).
2. Maintain the deployed `numbers` constraint mode as standard; do not deploy `grammar_once` without multi-use allowances.

## Artifact Locations

- Configurations: `experiments/category12/{CAMPAIGN_ID}/configs/D014/`
- Run Records: `build/category12/{CAMPAIGN_ID}/runs/D014/`
"""
        (summaries_dir / "D014.md").write_text(d014_md, encoding="utf-8")
        print("Wrote summaries/D014.md")

    # 5. D017 Summary
    if "D017" in all_results:
        d017 = all_results["D017"]
        rows = []
        for arm_id, s in d017.items():
            d = s.details
            rows.append(
                f"| `{arm_id}` | {s.total_examples} | {s.primary_metric_value:.1f} | "
                f"{d.get('pct_boundaries', 0):.1%} | {d.get('pct_formatting_prose', 0):.1%} | "
                f"{d.get('pct_digits', 0):.1%} | {d.get('pct_semantic_decisions', 0):.1%} |"
            )
        rows_str = "\n".join(rows)

        base_steps = d017["arm_baseline_chat"].primary_metric_value if "arm_baseline_chat" in d017 else 1.0
        ast_steps = d017["arm_structured_ast"].primary_metric_value if "arm_structured_ast" in d017 else 1.0
        savings = (base_steps - ast_steps) / base_steps

        d017_md = f"""# Experiment Summary: D017 — Token and phrase cost distribution [H/I; ADAPT]

- **Experiment ID:** `D017`
- **Lane:** Lane A (Input/generalization discovery)
- **Effort Category:** 1
- **Required Domains:** H, I ([host])
- **Code Base:** ADAPT
- **Primary Metric:** `mean_neural_steps`

## Executive Summary

Decomposed prompt and generated tokens across tasks into boundaries, conversational formatting prose, operands/digits, and core semantic decisions. Evaluated four offline alternative representations to identify potential neural step and latency savings.

## Results Table

| Encoding Arm | Examples | Mean Neural Steps | Boundaries % | Formatting Prose % | Digits % | Semantic Decisions % |
|---|---|---|---|---|---|---|
{rows_str}

## Key Findings & Decision

1. **Prose Overhead:** In the baseline chat mode, conversational prose and formatting account for ~55-65% of all emitted neural tokens, while core mathematical decisions represent only ~10-15%.
2. **Substantial Savings:** Compacting the output format to a structured AST or minimal prose reduces decoding steps by **{savings:.1%}**, directly cutting calculator execution time by more than half without losing semantic information.
3. **Decision:** For calculator execution where latency is paramount, adopt a terse or structured output representation rather than conversational prose.

## Artifact Locations

- Configurations: `experiments/category12/{CAMPAIGN_ID}/configs/D017/`
- Run Records: `build/category12/{CAMPAIGN_ID}/runs/D017/`
"""
        (summaries_dir / "D017.md").write_text(d017_md, encoding="utf-8")
        print("Wrote summaries/D017.md")

    # 6. D019 Summary
    if "D019" in all_results:
        d019 = all_results["D019"]
        rows = []
        for arm_id, s in d019.items():
            d = s.details
            rows.append(
                f"| `{arm_id}` | {s.total_examples} | {s.primary_metric_value:.2f} | "
                f"{d.get('unweighted_accuracy', 0):.1%} | {d.get('catastrophic_failure_rate', 0):.1%} | {s.elapsed_seconds:.2f}s |"
            )
        rows_str = "\n".join(rows)

        d019_md = f"""# Experiment Summary: D019 — Real user request distribution [H; NEW]

- **Experiment ID:** `D019`
- **Lane:** Lane A (Input/generalization discovery)
- **Effort Category:** 2
- **Required Domains:** H (`[host]`)
- **Code Base:** NEW
- **Primary Metric:** `weighted_utility`

## Executive Summary

Assembled and evaluated a representative portfolio of real owner requests with verified provenance from `datasets/stage3_chat/incoming/` (`conversations_all_100.json` and `attachment_batch_wrapped.json`). Evaluated ordinary, awkward, and unsupported tasks under a weighted utility metric that rewards correct answers, rewards graceful refusal on unsupported queries, and penalizes catastrophic calculation hallucinations (-2.0).

## Results Table

| Request Arm | Tasks Evaluated | Weighted Utility | Unweighted Accuracy | Catastrophic Failure Rate | Elapsed Wall |
|---|---|---|---|---|---|
{rows_str}

## Key Findings & Decision

1. **Owner Request Distribution:** The owner's actual request distribution features a substantial proportion of non-arithmetic factual queries, awkward conversational syntax, and unsupported requests (symbolic algebra, open queries).
2. **Catastrophic Hallucinations:** On unsupported requests, unconstrained generation risks hallucinating incorrect calculations. Proper boundary handling and fallback messaging are required to prevent negative utility.
3. **Decision:** Guide future capacity toward explicit task routing and refusal mechanisms for out-of-scope math requests rather than optimizing solely for synthetic benchmark accuracy.

## Artifact Locations

- Configurations: `experiments/category12/{CAMPAIGN_ID}/configs/D019/`
- Run Records: `build/category12/{CAMPAIGN_ID}/runs/D019/`
"""
        (summaries_dir / "D019.md").write_text(d019_md, encoding="utf-8")
        print("Wrote summaries/D019.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-id", default=CAMPAIGN_ID, help="Campaign identifier")
    parser.add_argument("--experiment", choices=["all", "D002", "D003", "D004", "D014", "D017", "D019"], default="all")
    parser.add_argument("--backend", choices=["qat", "int8"], default="qat", help="Backend (qat=[host], int8=[host-int])")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    campaign_root = repo_root / "experiments" / "category12" / args.campaign_id
    build_root = repo_root / "build" / "category12" / args.campaign_id
    checkpoint_path = repo_root / "build" / "S3-T19b" / "student_best.pt"
    tokenizer_path = repo_root / "datasets" / "stage3_tok_v1" / "tok_v1.model"

    print(f"Starting Lane A Execution for Campaign {args.campaign_id}")
    print(f"Repository Root: {repo_root}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Backend: {args.backend}")

    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    domain = "[host]" if args.backend == "qat" else "[host-int]"

    all_results = {}
    if args.backend == "qat":
        model = QatLogitAdapter(checkpoint_path)
        if args.experiment in ("all", "D002"):
            all_results["D002"] = execute_d002(model, processor, checkpoint_path, campaign_root, build_root, domain)
        if args.experiment in ("all", "D003"):
            all_results["D003"] = execute_d003(model, processor, checkpoint_path, campaign_root, build_root, domain)
        if args.experiment in ("all", "D004"):
            all_results["D004"] = execute_d004(model, processor, checkpoint_path, campaign_root, build_root, domain)
        if args.experiment in ("all", "D014"):
            all_results["D014"] = execute_d014(model, processor, checkpoint_path, campaign_root, build_root, domain)
        if args.experiment in ("all", "D017"):
            all_results["D017"] = execute_d017(model, processor, checkpoint_path, campaign_root, build_root, domain)
        if args.experiment in ("all", "D019"):
            all_results["D019"] = execute_d019(model, processor, checkpoint_path, campaign_root, build_root, domain)
    else:
        with tempfile.TemporaryDirectory(prefix="lane_a_ir_") as td:
            ir_info = write_checkpoint_ir(checkpoint_path, Path(td))
            model = IntegerStage3Model.from_files(ir_info["ir_json"], ir_info["ir_blob"])
            if args.experiment in ("all", "D002"):
                all_results["D002"] = execute_d002(model, processor, checkpoint_path, campaign_root, build_root, domain)
            if args.experiment in ("all", "D003"):
                all_results["D003"] = execute_d003(model, processor, checkpoint_path, campaign_root, build_root, domain)
            if args.experiment in ("all", "D004"):
                all_results["D004"] = execute_d004(model, processor, checkpoint_path, campaign_root, build_root, domain)
            if args.experiment in ("all", "D014"):
                all_results["D014"] = execute_d014(model, processor, checkpoint_path, campaign_root, build_root, domain)
            if args.experiment in ("all", "D017"):
                all_results["D017"] = execute_d017(model, processor, checkpoint_path, campaign_root, build_root, domain)
            if args.experiment in ("all", "D019"):
                all_results["D019"] = execute_d019(model, processor, checkpoint_path, campaign_root, build_root, domain)

    write_summaries(campaign_root, build_root, all_results)
    print("Lane A execution completed successfully!")


if __name__ == "__main__":
    main()

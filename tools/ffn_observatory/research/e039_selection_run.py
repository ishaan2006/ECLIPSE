"""E039 run on the 133 selection rows, shipped mode (runtime injection), constrained <calc> numbers [host].

Requires a committed hypothesis whose O48 stamp matches HEAD (same check as the O1 baseline). Reads the selection split and
the saved O1 baseline records only. No eval rows, no probe rows, no training, no weight change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import sentencepiece as spm
import torch

from reference.stage3_calc_evaluator import evaluate_expression_or_error
from tools.ffn_observatory.research.constrained_decoding import allowed_numbers
from tools.ffn_observatory.research.e039_run import (
    failure_class,
    fallback_summary,
    generate_constrained_shipped,
    transition_summary,
)
from tools.ffn_observatory.research.hypotheses import check_hypothesis_stamp
from tools.ffn_observatory.research.selection_baseline import (
    CHAT_TRAIN_PATH,
    REPOSITORY_ROOT,
    _load_student,
    answer_correct_from_reply_ids,
    require_selection_size,
    verify_stamp_matches_hypothesis,
)
from train.stage3_dataset import (
    CALC_CLOSE_ID,
    CALC_OPEN_ID,
    DEFAULT_TOKENIZER_PATH,
    END_TOKEN_ID,
    build_prompt_before_last_bot_turn,
    classify_first_calc_expression,
    encode_calc_result_tokens,
    gold_calc_result_from_reply,
    load_encoded_chat_jsonl,
    split_selection_rows_out_of_training,
)

# Specified E039 constant set (research plan, E039): every number seen in a training <calc> but absent from its prompt.
PLAN_CONSTANTS = (1000, 60, 100, 12, 3, 7, 16, 24, 36, 5280, 3600, 168, 365, 10, 2)
BASELINE_RECORDS = REPOSITORY_ROOT / "experiments/O1_selection_baseline/records_shipped_runtime_injection.jsonl"
CALC_SPAN = re.compile(r"<calc>(.*?)</calc>", re.DOTALL)
CONTEXT_WINDOW = 128


def _pieces(processor) -> dict[int, str]:
    pieces = {token: processor.decode([token]) for token in range(processor.get_piece_size())}
    pieces[CALC_OPEN_ID] = "<calc>"
    pieces[CALC_CLOSE_ID] = "</calc>"
    return pieces


def _baseline_rows() -> dict[str, dict]:
    rows = {}
    for line in BASELINE_RECORDS.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        rows[record["row_id"]] = record
    return rows


def run(*, stamp: Path, hypothesis: str, checkpoint: Path, output: Path, device: str,
        constants: tuple[int, ...] = PLAN_CONSTANTS, copy_scalar: float | None = None) -> dict:
    status = check_hypothesis_stamp(REPOSITORY_ROOT, hypothesis)
    verify_stamp_matches_hypothesis(stamp, current_status=status.status, current_commit=status.head_commit,
                                    current_blob=status.committed_blob_sha or "")
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    pieces = _pieces(processor)
    chat = load_encoded_chat_jsonl(CHAT_TRAIN_PATH, processor)
    _, rows = split_selection_rows_out_of_training(chat)
    require_selection_size(len(rows))
    model = _load_student(checkpoint, device, copy_scalar=copy_scalar)
    checkpoint_sha = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    baseline = _baseline_rows()

    def logits_fn(context):
        window = context[-CONTEXT_WINDOW:]
        with torch.no_grad():
            return model(torch.tensor([window], dtype=torch.long, device=device))[0, -1].float().cpu().numpy()

    records = []
    for index, example in enumerate(rows):
        prompt_ids, gold_bot = build_prompt_before_last_bot_turn(example.raw_conversation, processor)
        user_texts = [turn["text"] for turn in example.raw_conversation["turns"] if turn["role"] == "user"]
        allowed = allowed_numbers(" ".join(user_texts), constants=tuple(str(c) for c in constants))
        outcome = generate_constrained_shipped(
            logits_fn, prompt_ids=prompt_ids, pieces=pieces, allowed=allowed,
            inject=lambda result: encode_calc_result_tokens(result, processor),
            evaluate=evaluate_expression_or_error, open_token=CALC_OPEN_ID, close_token=CALC_CLOSE_ID,
            end_token=END_TOKEN_ID, max_new_tokens=45,
        )
        gold_result = gold_calc_result_from_reply(gold_bot)
        classified = classify_first_calc_expression(processor, outcome["generated"])
        gold_match = CALC_SPAN.search(gold_bot)
        gold_expression = gold_match.group(1) if gold_match else None
        produced_expression = classified["expression"]
        row_id = f"sel{index:03d}"
        records.append({
            "row_id": row_id,
            "category": example.category,
            "style": example.style,
            "prompt": user_texts[-1] if user_texts else "",
            "gold": gold_bot,
            "output": processor.decode([t for t in outcome["generated"] if t != END_TOKEN_ID]),
            "gold_result": gold_result,
            "expression": produced_expression,
            "allowed_numbers": sorted(allowed),
            "correct": answer_correct_from_reply_ids(processor, outcome["generated"], gold_result),
            "class": failure_class(gold_expression, produced_expression),
            "decision_steps": outcome["decision_steps"],
            "fallbacks": outcome["fallbacks"],
            "ended": outcome["ended"],
            "decode_mode": "shipped_runtime_injection_constrained",
            "checkpoint_sha256": checkpoint_sha,
            "label": "[host]",
        })

    base_records = []
    for row in records:
        base = baseline[row["row_id"]]
        base_class = failure_class(
            (CALC_SPAN.search(base["gold"]).group(1) if CALC_SPAN.search(base["gold"]) else None),
            (CALC_SPAN.search(base["output"]).group(1) if CALC_SPAN.search(base["output"]) else None),
        )
        base_records.append({"row_id": row["row_id"], "category": row["category"], "class": base_class,
                             "correct": bool(base["verdict"]["numerical_correct"])})

    output.mkdir(parents=True, exist_ok=True)
    (output / "records.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n",
                                          encoding="utf-8")
    fallback = fallback_summary(records)
    transitions = transition_summary(base_records, [
        {"row_id": r["row_id"], "class": r["class"], "correct": r["correct"], "category": r["category"]}
        for r in records])
    summary = {
        "label": "[host]", "device": device, "checkpoint_sha256": checkpoint_sha, "selection_rows": len(records),
        "constants": list(constants),
        "candidate_correct_rows": sum(r["correct"] for r in records),
        "baseline_correct_rows": sum(r["correct"] for r in base_records),
        "fallback": fallback, "transitions": transitions,
        "candidate_class_counts": _counts(records, "class"), "baseline_class_counts": _counts(base_records, "class"),
        "hypothesis": hypothesis, "stamp": str(stamp),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    outcomes_dir = output / "gate_inputs"
    outcomes_dir.mkdir(exist_ok=True)
    (outcomes_dir / "incumbent.json").write_text(json.dumps({"decode_mode": "shipped_runtime_injection", "outcomes": {
        r["row_id"]: r["correct"] for r in base_records}}, sort_keys=True), encoding="utf-8")
    (outcomes_dir / "candidate.json").write_text(json.dumps({"decode_mode": "shipped_runtime_injection", "outcomes": {
        r["row_id"]: r["correct"] for r in records}}, sort_keys=True), encoding="utf-8")
    return summary


def _counts(rows: list[dict], key: str) -> dict:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row[key]] = counts.get(row[key], 0) + 1
    return dict(sorted(counts.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stamp", required=True, type=Path)
    parser.add_argument("--hypothesis", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--constants", default=",".join(str(c) for c in PLAN_CONSTANTS),
                        help="comma-separated constant set; the plan's list by default")
    parser.add_argument("--copy-scalar", type=float, default=None,
                        help="inference copy-operator multiplier; defaults to checkpoint configuration")
    arguments = parser.parse_args(argv)
    constants = tuple(int(value) for value in arguments.constants.split(",") if value.strip())
    try:
        summary = run(stamp=arguments.stamp, hypothesis=arguments.hypothesis, checkpoint=arguments.checkpoint,
                      output=arguments.output, device=arguments.device, constants=constants,
                      copy_scalar=arguments.copy_scalar)
    except PermissionError as error:
        print(f"blocked: {error}")
        return 1
    print(json.dumps({k: summary[k] for k in ("candidate_correct_rows", "baseline_correct_rows", "fallback")},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

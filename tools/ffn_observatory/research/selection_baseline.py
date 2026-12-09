"""O1 baseline: per-row records for the current student on the 133 selection rows only [host].

This is a measurement, not an experiment: no weights change, no training, no eval rows are loaded.
Two decode paths are measured and labelled separately:
- raw_no_injection: the path E038 used to report 76/133 (train/stage3_dataset.py, no <calc> result injection).
- shipped_runtime_injection: the runtime path with <calc> result injection (generate_bot_reply_with_calc_runtime).

The run refuses to start unless its hypothesis is committed and matches its O48 stamp. Records are written only when the
selection split has exactly 133 rows. The reproduction result is reported either way.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import sentencepiece as spm
import torch

from tools.ffn_observatory.research.hypotheses import check_hypothesis_stamp
from train.stage3_dataset import (
    DEFAULT_TOKENIZER_PATH,
    build_prompt_before_last_bot_turn,
    classify_first_calc_expression,
    evaluate_arithmetic_eval_metrics,
    generate_bot_reply_with_calc_runtime,
    gold_calc_result_from_reply,
    load_encoded_chat_jsonl,
    split_selection_rows_out_of_training,
)
from train.stage3_model import Stage3Config, Stage3LanguageModel

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CHAT_TRAIN_PATH = REPOSITORY_ROOT / "datasets/stage3_chat/train/chat_train_45tok.jsonl"
CONFIG_PATH = REPOSITORY_ROOT / "train/configs/stage3_final.json"
EXPECTED_SELECTION_ROWS = 133
EXPECTED_REPRODUCTION_COUNT = 76
RAW_MODE = "raw_no_injection"
SHIPPED_MODE = "shipped_runtime_injection"


def answer_correct_from_reply_ids(processor, reply_ids, gold_result: str | None) -> bool:
    """Same rule as evaluate_arithmetic_eval_metrics: the first <calc> must evaluate to the gold result."""
    classified = classify_first_calc_expression(processor, list(reply_ids))
    return bool(classified["syntax_valid"] and gold_result is not None and classified["evaluated_result"] == gold_result)


def require_selection_size(count: int) -> None:
    if count != EXPECTED_SELECTION_ROWS:
        raise AssertionError(f"expected {EXPECTED_SELECTION_ROWS} selection rows, got {count}")


def check_reproduction(observed: int, expected: int = EXPECTED_REPRODUCTION_COUNT) -> dict:
    return {"status": "reproduced" if observed == expected else "not_reproduced",
            "observed": observed, "expected": expected}


def verify_stamp_matches_hypothesis(stamp_path: Path, *, current_status: str, current_commit: str,
                                    current_blob: str) -> None:
    """R48 at launch time: the hypothesis must be committed, and the stamp must name the same commit and blob."""
    if current_status != "committed-matching":
        raise PermissionError(f"hypothesis is not committed-matching (status {current_status}); commit it unchanged")
    stamp = json.loads(Path(stamp_path).read_text(encoding="utf-8"))
    if stamp.get("commit") != current_commit or stamp.get("hypothesis_blob_sha") != current_blob:
        raise PermissionError("stamp does not match the current commit or hypothesis blob")


def build_record(*, index: int, mode: str, metric_row: dict, checkpoint_sha256: str) -> dict:
    """One saved row in the failure-browser shape, with verdicts as measured (expression correctness is not measured)."""
    return {
        "row_id": f"sel{index:03d}",
        "split": "selection",
        "decode_mode": mode,
        "checkpoint_sha256": checkpoint_sha256,
        "category": metric_row.get("category"),
        "style": metric_row.get("style"),
        "prompt": metric_row.get("user_prompt"),
        "gold": metric_row.get("gold_bot_reply"),
        "output": metric_row.get("model_reply"),
        "gold_result": metric_row.get("gold_result"),
        "evaluated_result": metric_row.get("evaluated_result"),
        "expression": metric_row.get("expression"),
        "verdict": {
            "expression_correct": None,
            "numerical_correct": bool(metric_row.get("answer_correct")),
            "syntax_valid": bool(metric_row.get("syntax_valid")),
        },
        "ended": bool(metric_row.get("ended")),
        "label": "[host]",
    }


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_student(checkpoint: Path, device: str, *, copy_scalar: float | None = None) -> Stage3LanguageModel:
    document = json.loads(CONFIG_PATH.read_text())
    architecture = dict(document["config"])
    architecture["layer_types"] = tuple(architecture["layer_types"])
    if copy_scalar is not None:
        architecture["copy_operator_scalar"] = float(copy_scalar)
    model = Stage3LanguageModel(Stage3Config(**architecture)).to(device)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.eval()
    return model


def run(*, stamp: Path, hypothesis: str, checkpoint: Path, output: Path, device: str) -> dict:
    status = check_hypothesis_stamp(REPOSITORY_ROOT, hypothesis)
    verify_stamp_matches_hypothesis(stamp, current_status=status.status, current_commit=status.head_commit,
                                    current_blob=status.committed_blob_sha or "")
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    chat = load_encoded_chat_jsonl(CHAT_TRAIN_PATH, processor)
    _, rows = split_selection_rows_out_of_training(chat)
    require_selection_size(len(rows))
    model = _load_student(checkpoint, device)
    checkpoint_sha = _sha256(checkpoint)

    raw_metrics = evaluate_arithmetic_eval_metrics(model, rows, processor, device=device, keep_records=True)
    raw_rows = raw_metrics["records"]
    shipped_rows = []
    for example in rows:
        prompt_ids, gold_bot = build_prompt_before_last_bot_turn(example.raw_conversation, processor)
        reply_text, ended, generated = generate_bot_reply_with_calc_runtime(model, prompt_ids, processor, device=device)
        gold_result = gold_calc_result_from_reply(gold_bot)
        classified = classify_first_calc_expression(processor, generated)
        shipped_rows.append({
            "category": example.category,
            "style": example.style,
            "user_prompt": example.raw_conversation["turns"][-2]["text"],
            "gold_bot_reply": gold_bot,
            "model_reply": reply_text,
            "gold_result": gold_result,
            "evaluated_result": classified["evaluated_result"],
            "expression": classified["expression"],
            "syntax_valid": classified["syntax_valid"],
            "answer_correct": answer_correct_from_reply_ids(processor, generated, gold_result),
            "ended": ended,
        })

    output.mkdir(parents=True, exist_ok=True)
    summary = {"label": "[host]", "device": device, "checkpoint_sha256": checkpoint_sha,
               "selection_rows": len(rows), "hypothesis": hypothesis, "stamp": str(stamp), "modes": {}}
    for mode, metric_rows in ((RAW_MODE, raw_rows), (SHIPPED_MODE, shipped_rows)):
        records = [build_record(index=i, mode=mode, metric_row=r, checkpoint_sha256=checkpoint_sha)
                   for i, r in enumerate(metric_rows)]
        (output / f"records_{mode}.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n",
                                                      encoding="utf-8")
        observed = sum(r["verdict"]["numerical_correct"] for r in records)
        summary["modes"][mode] = {"correct_rows": observed, "rows": len(records),
                                  "reproduction": check_reproduction(observed)}
    summary["git_revision"] = subprocess.run(["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
                                             capture_output=True, text=True, check=False).stdout.strip()
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stamp", required=True, type=Path)
    parser.add_argument("--hypothesis", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="mps")
    arguments = parser.parse_args(argv)
    try:
        summary = run(stamp=arguments.stamp, hypothesis=arguments.hypothesis, checkpoint=arguments.checkpoint,
                      output=arguments.output, device=arguments.device)
    except PermissionError as error:
        print(f"blocked: {error}")
        return 1
    print(json.dumps(summary["modes"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

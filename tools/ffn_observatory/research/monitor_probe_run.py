"""Run the probe monitor for one checkpoint and mode [host]. Reads the frozen probe only through the F52 guard (monitor)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import sentencepiece as spm
import torch

from reference.stage3_calc_evaluator import evaluate_expression_or_error
from tools.ffn_observatory.research.constrained_decoding import allowed_numbers
from tools.ffn_observatory.research.e039_run import failure_class, generate_constrained_shipped
from tools.ffn_observatory.research.e039_selection_run import CONTEXT_WINDOW, PLAN_CONSTANTS, _pieces
from tools.ffn_observatory.research.monitor_probe import aggregate_probe, read_frozen_probe_for_monitor
from tools.ffn_observatory.research.selection_baseline import (
    REPOSITORY_ROOT,
    _load_student,
    answer_correct_from_reply_ids,
)
from tools.ffn_observatory.research.split_registry import probe_registry
from train.stage3_dataset import (
    CALC_CLOSE_ID,
    CALC_OPEN_ID,
    DEFAULT_TOKENIZER_PATH,
    END_TOKEN_ID,
    build_prompt_before_last_bot_turn,
    classify_first_calc_expression,
    encode_calc_result_tokens,
    generate_bot_reply_with_calc_runtime,
    gold_calc_result_from_reply,
)

FROZEN = REPOSITORY_ROOT / "experiments/F51_probe_split/frozen_v1"
CALC_SPAN = re.compile(r"<calc>(.*?)</calc>", re.DOTALL)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--candidate-id", required=True, help="frozen candidate identity recorded in the access log")
    parser.add_argument("--mode", required=True, choices=["baseline_shipped", "constrained_shipped"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="mps")
    arguments = parser.parse_args(argv)
    processor = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    pieces = _pieces(processor)
    model = _load_student(arguments.checkpoint, arguments.device)
    log = arguments.output.parent / "probe_access_log.jsonl"
    arguments.output.mkdir(parents=True, exist_ok=True)
    split_hash = probe_registry(FROZEN)["probe"]["sha256"]
    if split_hash is None:
        raise ValueError("frozen probe split is unavailable")
    rows = read_frozen_probe_for_monitor(FROZEN, purpose=f"probe monitor: {arguments.mode}", log_path=log,
                                         candidate_id=arguments.candidate_id, split_hash=split_hash)

    def logits_fn(context):
        with torch.no_grad():
            return model(torch.tensor([context[-CONTEXT_WINDOW:]], dtype=torch.long, device=arguments.device))[0, -1].float().cpu().numpy()

    results = []
    for index, row in enumerate(rows):
        user_text = row["turns"][0]["text"]
        prompt_ids, gold_bot = build_prompt_before_last_bot_turn(row, processor)
        gold_result = gold_calc_result_from_reply(gold_bot)
        gold_match = CALC_SPAN.search(gold_bot)
        gold_expression = gold_match.group(1) if gold_match else None
        if arguments.mode == "baseline_shipped":
            _, _, generated = generate_bot_reply_with_calc_runtime(model, prompt_ids, processor, device=arguments.device)
        else:
            allowed = allowed_numbers(user_text, constants=tuple(str(c) for c in PLAN_CONSTANTS))
            out = generate_constrained_shipped(
                logits_fn, prompt_ids=prompt_ids, pieces=pieces, allowed=allowed,
                inject=lambda result: encode_calc_result_tokens(result, processor),
                evaluate=evaluate_expression_or_error, open_token=CALC_OPEN_ID, close_token=CALC_CLOSE_ID,
                end_token=END_TOKEN_ID, max_new_tokens=45)
            generated = out["generated"]
        correct = answer_correct_from_reply_ids(processor, generated, gold_result)
        produced = classify_first_calc_expression(processor, generated)["expression"]
        results.append({"probe_index": index, "class": failure_class(gold_expression, produced),
                        "digit_length": row["probe_meta"]["digit_length"], "correct": correct,
                        "mode": arguments.mode, "label": "[host]"})
    summary = aggregate_probe(results)
    (arguments.output / "rows.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in results) + "\n", encoding="utf-8")
    (arguments.output / "summary.json").write_text(json.dumps(dict(summary, mode=arguments.mode, label="[host]"),
                                                              indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary["overall"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

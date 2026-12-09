"""Evaluate a model on the locked tool test set in the shipped decode mode.

    python -m tools.eval_stage3_tool_testset --gold-replay                      # plumbing check: must score 100% on feasible rows
    python -m tools.eval_stage3_tool_testset --integer-model M.json M.bin       # an exported integer student ([host-int])
    python -m tools.eval_stage3_tool_testset --integer-model M.json M.bin --out report.json --no-front-end

The test set is read only. A model is scored on every row except `check` rows (the line checker is not built). Rows whose gold reply
cannot finish inside the 45-token reply cap (injected results count) are reported as infeasible and also left out of
`overall_feasible`, so a model is not blamed for a limit of the design.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sentencepiece as spm

from reference.stage3_tool_constraint import load_tok_v1_pieces
from reference.stage3_tool_eval import DEFAULT_TEST_SET, evaluate_rows, evaluate_with_gold_replay, load_rows, summarize

ROOT = Path(__file__).resolve().parents[1]


def print_summary(summary: dict) -> None:
    print(f"rows {summary['rows']}, scored {summary['scored']}, skipped {summary['skipped']} (check rows), infeasible {len(summary['infeasible_rows'])}")
    print(f"overall {summary['overall']:.4f}   overall on feasible rows {summary['overall_feasible']:.4f}")
    print(f"translation exact {summary['translation_exact']:.4f}   equivalent {summary['translation_equivalent']:.4f}   "
          f"refusal recall {summary['refusal_recall']:.4f}   false refusals {summary['false_refusals']:.4f}   "
          f"constraint fallback rate {summary['constraint_fallback_rate']:.4f}")
    print("\nby behavior")
    for name, entry in summary["by_behavior"].items():
        print(f"  {name:12s} {entry['ok']:4d}/{entry['n']:<4d} {entry['rate']:.3f}")
    print("\nby category")
    for name, entry in summary["by_category"].items():
        print(f"  {name:22s} {entry['ok']:4d}/{entry['n']:<4d} {entry['rate']:.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--test-set", type=Path, default=DEFAULT_TEST_SET)
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "datasets/stage3_tok_v1/tok_v1.model")
    parser.add_argument("--vocab", type=Path, default=ROOT / "datasets/stage3_tok_v1/tok_v1.vocab")
    parser.add_argument("--gold-replay", action="store_true", help="stand-in model that writes the gold reply; checks the runtime and evaluator")
    parser.add_argument("--integer-model", nargs=2, metavar=("JSON", "BLOB"), help="exported integer student")
    parser.add_argument("--no-front-end", action="store_true", help="make the model write typed-math calls itself")
    parser.add_argument("--no-constraint", action="store_true", help="skip the tool-span decode constraint")
    parser.add_argument("--think-harder", action="store_true", help="enable Best-of-K <calc> beam search & tool-result verifier")
    parser.add_argument("--max-new-tokens", type=int, default=45, help="reply token limit (the calculator uses 24 in 2H mode and 45 in 4H mode)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, help="write the summary and every failing row as JSON")
    args = parser.parse_args()
    if bool(args.gold_replay) == bool(args.integer_model):
        parser.error("give exactly one of --gold-replay or --integer-model")
    tokenizer = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    pieces = load_tok_v1_pieces(args.vocab)
    rows = load_rows(args.test_set)
    if args.gold_replay:
        results = evaluate_with_gold_replay(rows, tokenizer, pieces, use_front_end=not args.no_front_end, limit=args.limit)
    else:
        from reference.stage3_integer_model import IntegerStage3Model

        model = IntegerStage3Model.from_files(*args.integer_model)
        results = evaluate_rows(rows, model, tokenizer, pieces, use_front_end=not args.no_front_end, limit=args.limit,
                                constrained=not args.no_constraint, think_harder=args.think_harder,
                                max_new_tokens=args.max_new_tokens)
    summary = summarize(results)
    print_summary(summary)
    if args.out:
        failures = [r for r in results if r["ok"] is False]
        args.out.write_text(json.dumps({"summary": summary, "failures": failures}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

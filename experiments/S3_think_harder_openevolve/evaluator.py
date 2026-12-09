"""OpenEvolve evaluator for Stage 3 Think Harder mode ([host-int] on test_v4.jsonl)."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sentencepiece as spm
from reference.stage3_integer_model import IntegerStage3Model
from reference.stage3_tool_eval import DEFAULT_TEST_SET, evaluate_rows, load_rows, summarize
from reference.stage3_tool_constraint import load_tok_v1_pieces
import reference.stage3_tool_runtime as rt


_CACHED_ENV = None


def _get_env():
    global _CACHED_ENV
    if _CACHED_ENV is None:
        tokenizer = spm.SentencePieceProcessor(model_file=str(ROOT / "datasets/stage3_tok_v1/tok_v1.model"))
        pieces = load_tok_v1_pieces(ROOT / "datasets/stage3_tok_v1/tok_v1.vocab")
        rows = load_rows(DEFAULT_TEST_SET)
        model = IntegerStage3Model.from_files(
            ROOT / "build/S3-T19/student_tool_int/stage3.eclipse.json",
            ROOT / "build/S3-T19/student_tool_int/stage3.eclipse.bin",
        )
        _CACHED_ENV = (rows, model, tokenizer, pieces)
    return _CACHED_ENV


def evaluate(program_path: str) -> dict:
    spec = importlib.util.spec_from_file_location("think_harder_candidate", program_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    rows, model, tokenizer, pieces = _get_env()
    rt.THINK_HARDER_HOOK = getattr(mod, "think_harder_select_call", None)
    rt.THINK_HARDER_TAIL_HOOK = getattr(mod, "think_harder_adjust_tail", None)
    rt.THINK_HARDER_PRE_HOOK = getattr(mod, "think_harder_pre_decision", None)

    t0 = time.perf_counter()
    results = evaluate_rows(rows, model, tokenizer, pieces, use_front_end=True, constrained=True, think_harder=True)
    elapsed = time.perf_counter() - t0
    summary = summarize(results)
    ms_per_row = (elapsed * 1000.0) / max(1, len(rows))
    false_refusal_penalty = 5.0 * float(summary["false_refusals"])
    combined_score = float(summary["overall_feasible"]) - false_refusal_penalty
    return {
        "combined_score": round(combined_score, 6),
        "overall": summary["overall"],
        "overall_feasible": summary["overall_feasible"],
        "translation_exact": summary["translation_exact"],
        "refusal_recall": summary["refusal_recall"],
        "false_refusals": summary["false_refusals"],
        "elapsed_s": round(elapsed, 3),
        "ms_per_row": round(ms_per_row, 2),
        "by_category": summary["by_category"],
        "failures": [r for r in results if r["ok"] is False],
    }


if __name__ == "__main__":
    target = sys.argv[1]
    res = evaluate(target)
    out_summary = {k: v for k, v in res.items() if k != "failures"}
    print(json.dumps(out_summary, indent=2))

"""Evaluator for S3-K7: Fast allowed-token list during <calc> spans."""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reference.stage3_tool_constraint import ToolSpanConstraint, load_tok_v1_pieces

VOCAB_PATH = REPO_ROOT / "datasets" / "stage3_tok_v1" / "tok_v1.vocab"
SPM_PATH = REPO_ROOT / "datasets" / "stage3_tok_v1" / "tok_v1.model"
VECTORS_PATH = REPO_ROOT / "golden" / "stage3_tools" / "vectors.json"
CACHE_PATH = REPO_ROOT / "build" / "S3_k7_calc_allowed_tokens" / "ref_cache.pkl"


def _load_pieces():
    return load_tok_v1_pieces(VOCAB_PATH)


def _load_cases():
    import sentencepiece as spm

    pieces = _load_pieces()
    sp = spm.SentencePieceProcessor(model_file=str(SPM_PATH))
    data = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
    cases = data["cases"]
    prepared = []
    for i, c in enumerate(cases):
        span = c["span"]
        ctx = f"Problem {i}: {span} and 12.5 or 360"
        toks = sp.encode(span)
        prepared.append((ctx, span, toks))
    return pieces, prepared


def _get_reference_traces():
    if CACHE_PATH.exists():
        with CACHE_PATH.open("rb") as f:
            return pickle.load(f)
    pieces, prepared = _load_cases()
    ref_traces = []
    t0 = time.perf_counter()
    for ctx, span, toks in prepared:
        ref = ToolSpanConstraint(ctx, pieces)
        steps = [ref.allowed_token_ids()]
        taken = []
        for tid in toks:
            if tid not in steps[-1]:
                break
            ref.advance(tid)
            taken.append(tid)
            steps.append(ref.allowed_token_ids())
        ref_traces.append((ctx, taken, steps))
    ref_ms = (time.perf_counter() - t0) * 1000.0
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_PATH.open("wb") as f:
        pickle.dump((ref_traces, ref_ms), f)
    return ref_traces, ref_ms


def evaluate(program_path: str) -> dict:
    try:
        spec = importlib.util.spec_from_file_location("candidate_k7", program_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        pieces = _load_pieces()

        # 1. Reference pass (cached on disk after first run so candidates evaluate quickly)
        ref_traces, ref_ms = _get_reference_traces()

        # 2. Candidate pass: build global tables + run exactness & timing
        t_build0 = time.perf_counter()
        tables = mod.build_global_tables(pieces)
        build_ms = (time.perf_counter() - t_build0) * 1000.0

        mismatches = 0
        total_steps = 0
        first_mismatch = ""

        t1 = time.perf_counter()
        for idx, (ctx, taken, steps) in enumerate(ref_traces):
            cand = mod.FastToolSpanConstraint(ctx, pieces, tables)
            got0 = cand.allowed_token_ids()
            total_steps += 1
            if got0 != steps[0]:
                mismatches += 1
                if not first_mismatch:
                    first_mismatch = f"case {idx} step 0: expected {steps[0][:10]} (len {len(steps[0])}), got {got0[:10]} (len {len(got0)})"
                continue
            for s_idx, tid in enumerate(taken, start=1):
                cand.advance(tid)
                got = cand.allowed_token_ids()
                total_steps += 1
                if got != steps[s_idx]:
                    mismatches += 1
                    if not first_mismatch:
                        first_mismatch = f"case {idx} step {s_idx} (after {tid}): expected len {len(steps[s_idx])}, got len {len(got)}"
                    break
        cand_ms = (time.perf_counter() - t1) * 1000.0

        exact_match = 1.0 if mismatches == 0 else 0.0
        speedup = (ref_ms / max(cand_ms, 1e-6)) if exact_match == 1.0 else 0.0

        return {
            "combined_score": float(speedup),
            "exact_match": float(exact_match),
            "mismatches": float(mismatches),
            "total_steps": float(total_steps),
            "ref_ms": float(round(ref_ms, 3)),
            "cand_ms": float(round(cand_ms, 3)),
            "build_ms": float(round(build_ms, 3)),
            "artifacts": {
                "cases": len(ref_traces),
                "total_steps": total_steps,
                "mismatches": mismatches,
                "first_mismatch": first_mismatch,
                "ref_ms": round(ref_ms, 3),
                "cand_ms": round(cand_ms, 3),
                "build_ms": round(build_ms, 3),
                "speedup": round(speedup, 4),
            },
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "combined_score": 0.0,
            "exact_match": 0.0,
            "error": str(exc),
            "artifacts": {"traceback": traceback.format_exc()},
        }


if __name__ == "__main__":
    print(json.dumps(evaluate(str(Path(__file__).with_name("initial_program.py"))), indent=2))

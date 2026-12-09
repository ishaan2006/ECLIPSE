"""Shared helpers for the X-series bank-comparison experiments [host].

Builds prompt+greedy-reply token sequences for the shipped student, writes observatory input files, runs one
`collect` per sample set, and exports the per-neuron CSV. Greedy decode rules (named, never mixed within an arm):
- "shipped": generate_bot_reply_with_calc_runtime (no number constraint, <calc> result injection). This is the
  path behind the O1 76/133 baseline.
- "constrained": generate_constrained_shipped with allowed numbers taken from the user prompt plus the E039
  plan constants (the path behind E039/E045, 111/133 on selection).
Sequence fed to collect = prompt_ids + generated_ids with the final <end> dropped (training convention
token_ids[:-1]).
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import sentencepiece as spm
import torch

from reference.stage3_calc_evaluator import evaluate_expression_or_error
from tools.ffn_observatory.research.constrained_decoding import allowed_numbers
from tools.ffn_observatory.research.e039_run import generate_constrained_shipped
from tools.ffn_observatory.research.e039_selection_run import PLAN_CONSTANTS, _pieces
from tools.ffn_observatory.research.selection_baseline import CONFIG_PATH, REPOSITORY_ROOT, _load_student
from train.stage3_dataset import (
    CALC_CLOSE_ID,
    CALC_OPEN_ID,
    DEFAULT_TOKENIZER_PATH,
    END_TOKEN_ID,
    encode_calc_result_tokens,
    generate_bot_reply_with_calc_runtime,
)

CHECKPOINT = REPOSITORY_ROOT / "build/S3-T19b/student_best.pt"
PYTHON = sys.executable
MODEL_MAX_SEQUENCE_LENGTH = 128


def load_processor() -> spm.SentencePieceProcessor:
    return spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))


def prompt_ids_for_user_text(processor, user_text: str, style: str = "ste") -> list[int]:
    tag = "<ste>" if style == "ste" else "<normal>"
    return processor.encode(f"{tag}<user>{user_text}<bot>", out_type=int)


def greedy_reply_ids(model, processor, prompt_ids: list[int], *, user_text: str, mode: str, device: str) -> list[int]:
    if mode == "shipped":
        return generate_bot_reply_with_calc_runtime(model, prompt_ids, processor, device=device)[2]
    if mode != "constrained":
        raise ValueError(f"unknown decode mode {mode!r}")
    pieces = _pieces(processor)
    allowed = allowed_numbers(user_text, constants=tuple(str(c) for c in PLAN_CONSTANTS))

    def logits_fn(context):
        with torch.no_grad():
            return model(torch.tensor([context[-128:]], dtype=torch.long, device=device))[0, -1].float().cpu().numpy()

    return generate_constrained_shipped(
        logits_fn, prompt_ids=prompt_ids, pieces=pieces, allowed=allowed,
        inject=lambda result: encode_calc_result_tokens(result, processor),
        evaluate=evaluate_expression_or_error, open_token=CALC_OPEN_ID, close_token=CALC_CLOSE_ID,
        end_token=END_TOKEN_ID, max_new_tokens=45)["generated"]


def build_sequence(prompt_ids: list[int], generated: list[int]) -> list[int]:
    full = list(prompt_ids) + list(generated)
    if full and full[-1] == END_TOKEN_ID:
        full = full[:-1]
    return full[-MODEL_MAX_SEQUENCE_LENGTH:]  # generation also feeds only the last 128 tokens


def load_student_on(device: str, copy_scalar: float | None = None):
    return _load_student(CHECKPOINT, device, copy_scalar=copy_scalar)


def collect_set(*, name: str, samples: list[dict], out_root: Path, checkpoint: Path = CHECKPOINT,
                device: str = "mps") -> Path:
    """samples: [{sample_id, token_ids, group?}]. Returns the run directory; writes input and provenance next to it."""
    out_root.mkdir(parents=True, exist_ok=True)
    input_path = out_root / f"{name}.input.jsonl"
    provenance_path = out_root / f"{name}.provenance.json"
    run_dir = out_root / f"{name}.run"
    input_path.write_text("\n".join(json.dumps(s, sort_keys=True) for s in samples) + "\n", encoding="utf-8")
    provenance_path.write_text(json.dumps({"tokenizer_sha256": hashlib.sha256(
        Path(DEFAULT_TOKENIZER_PATH).read_bytes()).hexdigest()}), encoding="utf-8")
    subprocess.run([PYTHON, "-m", "tools.ffn_observatory", "collect", "--adapter", "stage3-sequence", "--config",
                    str(CONFIG_PATH), "--checkpoint", str(checkpoint), "--input", str(input_path),
                    "--input-provenance", str(provenance_path), "--output", str(run_dir), "--device", device],
                   check=True, cwd=REPOSITORY_ROOT, capture_output=True, text=True)
    csv_path = out_root / f"{name}.neurons.csv"
    subprocess.run([PYTHON, "-m", "tools.ffn_observatory", "export", "--run", str(run_dir), "--format", "csv",
                    "--output", str(csv_path)], check=True, cwd=REPOSITORY_ROOT, capture_output=True)
    return csv_path


def read_neuron_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def silent_neuron_set(rows: list[dict]) -> set[tuple[str, int]]:
    """Neurons with at least one opportunity and zero activations. Zero-opportunity banks are unobserved, not silent."""
    return {(r["bank_identifier"], int(r["neuron_index"])) for r in rows
            if int(r["bank_opportunities"]) > 0 and int(r["activation_count"]) == 0}


def layer_expert_share(rows: list[dict]) -> dict[int, dict[str, float]]:
    """Per layer, share of routed-bank opportunities per expert (opportunity count is read once per bank)."""
    per_bank: dict[str, tuple[int, int]] = {}
    for r in rows:
        if r["bank_kind"] == "routed":
            per_bank[r["bank_identifier"]] = (int(r["layer_index"]), int(r["bank_opportunities"]))
    totals: dict[int, int] = {}
    for layer, opportunities in per_bank.values():
        totals[layer] = totals.get(layer, 0) + opportunities
    shares: dict[int, dict[str, float]] = {}
    for bank, (layer, opportunities) in per_bank.items():
        shares.setdefault(layer, {})[bank] = opportunities / totals[layer] if totals[layer] else 0.0
    return shares


def total_variation(first: dict[str, float], second: dict[str, float]) -> float:
    keys = set(first) | set(second)
    return 0.5 * sum(abs(first.get(k, 0.0) - second.get(k, 0.0)) for k in keys)


def layer_saturation_rate(rows: list[dict]) -> dict[int, float | None]:
    """saturation_count / activation_count per layer over all banks; None when nothing activated."""
    sat: dict[int, int] = {}
    act: dict[int, int] = {}
    for r in rows:
        layer = int(r["layer_index"])
        sat[layer] = sat.get(layer, 0) + int(r["saturation_count"] or 0)
        act[layer] = act.get(layer, 0) + int(r["activation_count"])
    return {layer: (sat[layer] / act[layer] if act[layer] else None) for layer in sorted(act)}


def layer_mean_activation_rate(rows: list[dict]) -> dict[int, float]:
    """Activations per neuron-opportunity per layer (sum activation_count / sum bank_opportunities)."""
    act: dict[int, int] = {}
    opp: dict[int, int] = {}
    for r in rows:
        layer = int(r["layer_index"])
        act[layer] = act.get(layer, 0) + int(r["activation_count"])
        opp[layer] = opp.get(layer, 0) + int(r["bank_opportunities"])
    return {layer: (act[layer] / opp[layer] if opp[layer] else 0.0) for layer in sorted(act)}


def top_bank_share_differences(first: dict[int, dict[str, float]], second: dict[int, dict[str, float]],
                               limit: int) -> list[dict]:
    """Banks ranked by |share(first) - share(second)|; difference is signed (first minus second)."""
    banks = {b for layer in first.values() for b in layer} | {b for layer in second.values() for b in layer}
    flat_first = {b: s for layer in first.values() for b, s in layer.items()}
    flat_second = {b: s for layer in second.values() for b, s in layer.items()}
    entries = [{"bank": b, "share_first": flat_first.get(b, 0.0), "share_second": flat_second.get(b, 0.0),
                "difference": flat_first.get(b, 0.0) - flat_second.get(b, 0.0)} for b in sorted(banks)]
    return sorted(entries, key=lambda e: -abs(e["difference"]))[:limit]


def collect_arm_stats(*, name: str, samples: list[dict], out_root: Path) -> dict:
    rows = read_neuron_csv(collect_set(name=name, samples=samples, out_root=out_root))
    return {"share": layer_expert_share(rows), "act": layer_mean_activation_rate(rows),
            "neuron_counts": {(r["bank_identifier"], int(r["neuron_index"])): int(r["activation_count"]) for r in rows},
            "opportunities": {r["bank_identifier"]: int(r["bank_opportunities"]) for r in rows}}


def jaccard(first: set, second: set) -> float:
    if not first and not second:
        return 1.0
    return len(first & second) / len(first | second)

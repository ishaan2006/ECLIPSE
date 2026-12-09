"""Run the E039 drift guard against incumbent and constrained shipped modes [host]."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reference.stage3_calc_evaluator import evaluate_expression_or_error
from tools.ffn_observatory.research.constrained_decoding import allowed_numbers
from tools.ffn_observatory.research.e039_run import generate_constrained_shipped
from tools.ffn_observatory.research.e039_selection_run import PLAN_CONSTANTS, _pieces
from tools.ffn_observatory.research.monitor_drift import build_drift_result
from train.stage3_dataset import (
    CALC_CLOSE_ID,
    CALC_OPEN_ID,
    END_TOKEN_ID,
    build_prompt_before_last_bot_turn,
    classify_first_calc_expression,
    encode_calc_result_tokens,
    evaluate_bot_token_loss,
    evaluate_story_validation_loss,
    generate_bot_reply_with_calc_runtime,
    load_encoded_chat_jsonl,
)
from train.stage3_model import Stage3Config, Stage3LanguageModel

EVAL_DIR = ROOT / "datasets/stage3_chat/eval"
ARITHMETIC_EVAL = ROOT / "datasets/stage3_chat/arithmetic/arith_unit_eval.jsonl"
STORY_VALID = ROOT / "datasets/stage3_tok_v1/valid_tokens_uint16.bin"
CHECKPOINT = ROOT / "build/S3-T19b/student_best.pt"
CONFIG = ROOT / "train/configs/stage3_final.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_inputs(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing drift guard inputs: " + ", ".join(missing))


def _load_student(device: str, config_path: Path, checkpoint_path: Path) -> torch.nn.Module:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = dict(raw["config"])
    cfg["layer_types"] = tuple(cfg["layer_types"])
    model = Stage3LanguageModel(Stage3Config(**cfg)).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def _syntax_rate(model, examples, processor, pieces, device: str, constrained: bool) -> float:
    model.eval()
    valid = 0
    for example in examples:
        prompt, _ = build_prompt_before_last_bot_turn(example.raw_conversation, processor)
        if constrained:
            user_text = example.raw_conversation["turns"][-2]["text"]
            allowed = allowed_numbers(user_text, constants=tuple(str(c) for c in PLAN_CONSTANTS))

            def logits_fn(context):
                tokens = torch.tensor([context[-128:]], dtype=torch.long, device=device)
                return model(tokens)[0, -1].float().cpu().tolist()

            generated = generate_constrained_shipped(
                logits_fn,
                prompt_ids=prompt,
                pieces=pieces,
                allowed=allowed,
                inject=lambda result: encode_calc_result_tokens(result, processor),
                evaluate=evaluate_expression_or_error,
                open_token=CALC_OPEN_ID,
                close_token=CALC_CLOSE_ID,
                end_token=END_TOKEN_ID,
                max_new_tokens=45,
            )["generated"]
        else:
            _, _, generated = generate_bot_reply_with_calc_runtime(
                model, prompt, processor, max_new_tokens=45, device=device
            )
        classified = classify_first_calc_expression(processor, generated)
        valid += int(bool(classified["syntax_valid"]))
    return valid / len(examples) if examples else float("nan")


def run_guard(*, device: str = "mps", output: Path, assets_root: Path = ROOT) -> dict:
    assets_root = assets_root.resolve()
    checkpoint = assets_root / "build/S3-T19b/student_best.pt"
    config = assets_root / "train/configs/stage3_final.json"
    tokenizer = assets_root / "datasets/stage3_tok_v1/tok_v1.model"
    eval_dir = assets_root / "datasets/stage3_chat/eval"
    arithmetic_eval = assets_root / "datasets/stage3_chat/arithmetic/arith_unit_eval.jsonl"
    story_valid = assets_root / "datasets/stage3_tok_v1/valid_tokens_uint16.bin"
    inputs = [
        checkpoint,
        config,
        tokenizer,
        eval_dir / "general_45tok.jsonl",
        eval_dir / "name_recall_45tok.jsonl",
        eval_dir / "calc_45tok.jsonl",
        arithmetic_eval,
        story_valid,
    ]
    _require_inputs(inputs)
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer))
    model = _load_student(device, config, checkpoint)
    eval_examples = []
    for name in ("general_45tok.jsonl", "name_recall_45tok.jsonl", "calc_45tok.jsonl"):
        eval_examples.extend(load_encoded_chat_jsonl(eval_dir / name, processor))
    arithmetic_examples = load_encoded_chat_jsonl(arithmetic_eval, processor)
    if len(arithmetic_examples) != 150:
        raise ValueError(f"expected authorized final-candidate eval to contain 150 rows, got {len(arithmetic_examples)}")
    story_tokens = np.memmap(story_valid, dtype="<u2", mode="r")
    pieces = _pieces(processor)

    measurements = {}
    for label, constrained in (("incumbent", False), ("candidate", True)):
        measurements[label] = {
            "45_token_loss": evaluate_bot_token_loss(model, eval_examples, seq_len=128, device=device),
            "story_loss": evaluate_story_validation_loss(model, story_tokens, device=device),
            "syntax_rate": _syntax_rate(model, arithmetic_examples, processor, pieces, device, constrained),
        }
    result = build_drift_result(candidate=measurements["candidate"], incumbent=measurements["incumbent"])
    result.update({
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "decode_modes": {"incumbent": "shipped_runtime_injection", "candidate": "constrained_shipped_runtime_injection"},
        "sample_counts": {"45_token_eval": len(eval_examples), "story_validation_tokens": len(story_tokens),
                          "arithmetic_syntax_eval": len(arithmetic_examples)},
        "inputs_sha256": {str(path): _sha256(path) for path in inputs if path != checkpoint},
        "device": device,
        "label": "[host]",
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="mps")
    parser.add_argument("--assets-root", type=Path, default=ROOT,
                        help="repository checkout containing ignored checkpoints and datasets")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/E039_drift_guard/drift_guard.json")
    args = parser.parse_args(argv)
    result = run_guard(device=args.device, output=args.output, assets_root=args.assets_root)
    print(json.dumps({"status": result["status"], "candidate": result["candidate"]["metrics"]}, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

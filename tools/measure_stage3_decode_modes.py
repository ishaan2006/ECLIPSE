"""E048: score one Stage 3 decode mode on the 133-row selection split (never the arithmetic eval).

One invocation runs one (backend, constraint, prompt encoding, injection) combination and writes per-row records.
Records hold model output and the gold result only, never dataset text (datasets stay out of git).
Run as a module from the repository root. Gitignored assets (checkpoint, tokenizer, training file) are read from
``--assets-root`` so the tool also works in a worktree.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from compiler.export_stage3_integer_parameters import write_checkpoint_ir
from reference.stage3_chat_runtime import CALC_CLOSE_ID, encode_prompt_segments, generate_chat_reply
from reference.stage3_integer_model import IntegerStage3Model

BACKENDS = ("int8", "packed32", "qat")
CONSTRAINTS = ("none", "numbers", "grammar", "grammar_once")
EXPECTED_SELECTION_ROWS = 133


def prompt_segments_before_last_bot_turn(conversation: dict) -> tuple[list[str], str]:
    """Segments in training-encoder order up to and including the final ``<bot>``, plus the gold reply text."""
    from train.stage3_dataset import CALC_SPAN_RE

    turns = conversation["turns"]
    last_bot_index = max(index for index, turn in enumerate(turns) if turn["role"] == "bot")
    active_style = conversation["style"]
    segments = ["<ste>" if active_style == "ste" else "<normal>"]
    style_change_pending = False
    for turn in turns[: last_bot_index + 1]:
        if turn["role"] == "user":
            segments.append(f"<user>{turn['text']}")
            if turn.get("style_after") in ("ste", "normal"):
                active_style = turn["style_after"]
                style_change_pending = True
            continue
        if style_change_pending:
            segments.append("<ste>" if active_style == "ste" else "<normal>")
            style_change_pending = False
        segments.append("<bot>")
        if turn is turns[last_bot_index]:
            break
        text = turn["text"]
        cursor = 0
        for match in CALC_SPAN_RE.finditer(text):
            if match.start() > cursor:
                segments.append(text[cursor : match.start()])
            segments.append(match.group(1))
            segments.append(match.group(3))
            cursor = match.end()
        if cursor < len(text):
            segments.append(text[cursor:])
        segments.append("<end>")
    return segments, str(turns[last_bot_index]["text"])


class QatLogitAdapter:
    """Expose the float QAT model through the integer-runtime interface ([host], exploratory only)."""

    def __init__(self, checkpoint_path: Path) -> None:
        import torch

        from train.stage3_model import Stage3Config, Stage3LanguageModel

        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = dict(saved["config"])
        config["layer_types"] = tuple(config["layer_types"])
        self.torch = torch
        self.model = Stage3LanguageModel(Stage3Config(**config))
        self.model.load_state_dict(saved["model_state_dict"])
        self.model.eval()

    def forward(self, token_ids):
        with self.torch.no_grad():
            logits = self.model(self.torch.tensor([list(token_ids)], dtype=self.torch.long))[0, -1]
        return np.rint(logits.double().numpy() * 128.0).astype(np.int64)


def load_backend(backend: str, checkpoint_path: Path, assets_root: Path, work_directory: Path):
    if backend == "qat":
        return QatLogitAdapter(checkpoint_path)
    ir_info = write_checkpoint_ir(checkpoint_path, work_directory)
    if backend == "int8":
        return IntegerStage3Model.from_files(ir_info["ir_json"], ir_info["ir_blob"])
    # packed32: grouped INT4 storage from S3-T21, reconstructed to the integer codes the calculator would use.
    packer_path = assets_root / "compiler/pack_stage3_model.py"
    spec = importlib.util.spec_from_file_location("pack_stage3_model", packer_path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"S3-T21 packer not found at {packer_path}")
    packer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packer)
    metadata = json.loads(Path(ir_info["ir_json"]).read_text(encoding="utf-8"))
    packed_metadata, payload = packer.pack_ir(metadata, Path(ir_info["ir_blob"]).read_bytes(), group_size=32)
    restored_metadata, restored_blob = packer.unpack_ir(packed_metadata, payload)
    return IntegerStage3Model(restored_metadata, restored_blob)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--constraint", choices=CONSTRAINTS, required=True)
    parser.add_argument("--prompt-encoding", choices=("whole", "segments"), required=True)
    parser.add_argument("--injection", choices=("strip929", "keep929"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--row-limit", type=int, default=None, help="smoke runs only; the result is marked partial")
    arguments = parser.parse_args()

    import sentencepiece as spm

    from train.stage3_dataset import (
        build_prompt_before_last_bot_turn,
        classify_first_calc_expression,
        encode_conversation_with_bot_and_calc_mask,
        gold_calc_result_from_reply,
        load_encoded_chat_jsonl,
        split_selection_rows_out_of_training,
    )

    tokenizer_path = arguments.assets_root / "datasets/stage3_tok_v1/tok_v1.model"
    training_path = arguments.assets_root / "datasets/stage3_chat/train/chat_train_45tok.jsonl"
    checkpoint_path = arguments.assets_root / "build/S3-T19b/student_best.pt"
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    examples = load_encoded_chat_jsonl(training_path, processor, max_seq_len=128)
    _, selection = split_selection_rows_out_of_training(examples)
    if len(selection) != EXPECTED_SELECTION_ROWS:
        raise ValueError(f"selection split has {len(selection)} rows, expected {EXPECTED_SELECTION_ROWS}")
    if arguments.row_limit is not None:
        selection = selection[: arguments.row_limit]

    started = time.time()
    records = []
    with tempfile.TemporaryDirectory(prefix="e048_ir_") as work_directory:
        model = load_backend(arguments.backend, checkpoint_path, arguments.assets_root, Path(work_directory))
        for row_index, example in enumerate(selection):
            conversation = example.raw_conversation
            whole_prompt_ids, gold_text = build_prompt_before_last_bot_turn(conversation, processor)
            segments, gold_text_from_segments = prompt_segments_before_last_bot_turn(conversation)
            segment_prompt_ids = encode_prompt_segments(processor, segments)
            trained_ids = list(encode_conversation_with_bot_and_calc_mask(conversation, processor).token_ids)
            if gold_text != gold_text_from_segments or trained_ids[: len(segment_prompt_ids)] != segment_prompt_ids:
                raise ValueError(f"row {row_index}: segment prompt is not a prefix of the training encoding")
            prompt_ids = segment_prompt_ids if arguments.prompt_encoding == "segments" else list(whole_prompt_ids)
            # A prompt longer than the 128-token context is legal: the runtime keeps the last 128 tokens.
            result = generate_chat_reply(
                model, prompt_ids, processor,
                calc_constraint_mode=None if arguments.constraint == "none" else arguments.constraint,
                keep_result_leading_space=arguments.injection == "keep929",
            )
            classified = classify_first_calc_expression(processor, result.generated_token_ids)
            gold_result = gold_calc_result_from_reply(gold_text)
            records.append({
                "row_index": row_index,
                "category": example.category,
                "gold_result": gold_result,
                "prompt_token_count": len(prompt_ids),
                "generated_token_ids": result.generated_token_ids,
                "reply_text": processor.decode(result.generated_token_ids),
                "expression": classified["expression"],
                "syntax_valid": bool(classified["syntax_valid"]),
                "answer_correct": bool(
                    classified["syntax_valid"] and gold_result is not None
                    and classified["evaluated_result"] == gold_result
                ),
                "calc_close_count": result.generated_token_ids.count(CALC_CLOSE_ID),
                "ended": result.ended,
                "model_steps": len(result.model_step_logit_hashes),
                "constrained_steps": sum(
                    1 for step in result.model_step_logit_hashes if "constrained_candidate_count" in step
                ),
                "dead_end_steps": sum(
                    1 for step in result.model_step_logit_hashes if step.get("constrained_candidate_count") == 0
                ),
            })

    rows = len(records)
    summary = {
        "experiment_id": "E048_deployed_decode_mode",
        "label": "[host]" if arguments.backend == "qat" else "[host-int]",
        "backend": arguments.backend,
        "constraint": arguments.constraint,
        "prompt_encoding": arguments.prompt_encoding,
        "injection": arguments.injection,
        "partial_smoke_run": arguments.row_limit is not None,
        "rows": rows,
        "answer_correct_rows": sum(record["answer_correct"] for record in records),
        "syntax_valid_rows": sum(record["syntax_valid"] for record in records),
        "rows_with_calc_span": sum(record["expression"] is not None for record in records),
        "rows_with_repeated_calc_close": sum(record["calc_close_count"] >= 2 for record in records),
        "ended_rows": sum(record["ended"] for record in records),
        "dead_end_steps": sum(record["dead_end_steps"] for record in records),
        "model_steps": sum(record["model_steps"] for record in records),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "training_file_sha256": hashlib.sha256(training_path.read_bytes()).hexdigest(),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps({"summary": summary, "records": records}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

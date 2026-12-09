"""Build three synthetic Stage 3 integer greedy-decoding goldens from a checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from compiler.export_stage3_integer_parameters import write_checkpoint_ir
from reference.stage3_chat_runtime import (
    SHIPPED_CALC_CONSTRAINT_MODE,
    SHIPPED_KEEP_RESULT_LEADING_SPACE,
    generate_chat_reply,
)
from reference.stage3_integer_model import IntegerStage3Model

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "build/S3-T17/winner_checkpoint.pt"
DEFAULT_TOKENIZER = ROOT / "datasets/stage3_tok_v1/tok_v1.model"
DEFAULT_OUTPUT = ROOT / "golden/stage3"
FIXTURES = (
    ("calc", "<ste><user>what is 6 * 7?<bot>"),
    ("name_recall", "<ste><user>my name is Maya<end><bot>your name is Maya<end><user>what is my name?<bot>"),
    ("style_switch", "<ste><user>talk normally<normal><bot>"),
)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def build_goldens(checkpoint: Path, tokenizer_path: Path, output_path: Path, group_size: int | None = None) -> dict:
    import sentencepiece as spm

    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = _sha256(checkpoint.read_bytes())
    tokenizer_hash = _sha256(tokenizer_path.read_bytes())
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    if processor.get_piece_size() != 1024:
        raise ValueError(f"tok_v1 must have 1,024 pieces, found {processor.get_piece_size()}")

    # Keep intermediate IR local to the requested output tree, then remove it.
    with tempfile.TemporaryDirectory(prefix=".stage3_integer_ir_", dir=output_path) as temp_dir:
        ir_info = write_checkpoint_ir(checkpoint, Path(temp_dir))
        metadata = json.loads(Path(ir_info["ir_json"]).read_text())
        blob = Path(ir_info["ir_blob"]).read_bytes()
        if group_size is not None:
            from compiler.pack_stage3_model import pack_ir, unpack_ir
            packed_metadata, payload = pack_ir(metadata, blob, group_size)
            metadata, blob = unpack_ir(packed_metadata, payload)
        model = IntegerStage3Model(metadata, blob)
        ir_blob_hash = _sha256(blob)
        runs = []
        for name, prompt_text in FIXTURES:
            prompt_ids = [int(v) for v in processor.encode(prompt_text, out_type=int)]
            if len(prompt_ids) > 128:
                raise ValueError(f"fixture {name} exceeds the 128-token context")
            result = generate_chat_reply(model, prompt_ids, processor, max_new_tokens=32)
            payload = {
                "fixture_only_prompt": prompt_text,
                "prompt_token_ids": prompt_ids,
                **result.to_dict(),
                "decoded_generated_text": processor.decode(result.generated_token_ids),
            }
            run_path = output_path / f"{name}.json"
            run_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            runs.append({
                "name": name,
                "path": run_path.name,
                "sha256": _sha256(run_path.read_bytes()),
                "prompt_tokens": len(prompt_ids),
                "generated_tokens_including_injections": len(result.generated_token_ids),
                "model_steps": len(result.model_step_logit_hashes),
                "ended": result.ended,
            })

    manifest = {
        "format": "stage3_integer_greedy_golden_v1",
        "label": "[host-int]",
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": tokenizer_hash,
        "integer_ir_blob_sha256": ir_blob_hash,
        "max_new_tokens": 32,
        "group_size": group_size,
        "context_cap": 128,
        "reply_cap": 45,
        "calc_constraint_mode": SHIPPED_CALC_CONSTRAINT_MODE,
        "keep_result_leading_space": SHIPPED_KEEP_RESULT_LEADING_SPACE,
        "fixtures_are_synthetic_and_not_training_data": True,
        "runs": runs,
    }
    manifest_path = output_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--group-size", type=int, choices=(16, 32))
    args = parser.parse_args()
    print(json.dumps(build_goldens(args.checkpoint, args.tokenizer, args.output, args.group_size), indent=2))


if __name__ == "__main__":
    main()

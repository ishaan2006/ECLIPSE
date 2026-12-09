"""Create a minimal tar.gz bundle for running Stage 3 training, export, and eval on Google Colab."""
from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "build/colab_stage3_bundle.tar.gz"

CODE_DIRS = ("train", "reference", "compiler", "tools")
DATA_PATHS = (
    "third_party/llama2.c/model.py",
    "golden/stage3_toolset",
    "datasets/stage3_tok_v1/tok_v1.model",
    "datasets/stage3_tok_v1/tok_v1.vocab",
    "datasets/stage3_tok_v1/manifest.json",
    "datasets/stage3_tok_v1/train_tokens_uint16.bin",
    "datasets/stage3_tok_v1/valid_tokens_uint16.bin",
    "datasets/stage3_tool_train",
    "datasets/stage3_chat/eval",
    "datasets/stage3_chat/arithmetic/arith_unit_eval.jsonl",
    "train/configs/stage3_final.json",
    "build/S3-T17/winner_checkpoint.pt",
    "build/S3-T18/teacher_chat.pt",
    "build/S3-T18/teacher_tool.pt",
    "build/S3-T19/student_tool.pt",
)


def build_bundle(output_path: Path = DEFAULT_OUTPUT) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    with tarfile.open(output_path, "w:gz") as tar:
        for dirname in CODE_DIRS:
            base = ROOT / dirname
            for path in sorted(base.rglob("*")):
                if "__pycache__" in path.parts or path.is_dir():
                    continue
                if path.suffix in (".py", ".json"):
                    tar.add(path, arcname=str(path.relative_to(ROOT)))
                    added += 1
        for rel in DATA_PATHS:
            target = ROOT / rel
            if not target.exists():
                raise FileNotFoundError(f"missing required Colab input: {target}")
            if target.is_dir():
                for path in sorted(target.rglob("*")):
                    if "__pycache__" in path.parts or path.is_dir():
                        continue
                    tar.add(path, arcname=str(path.relative_to(ROOT)))
                    added += 1
            else:
                tar.add(target, arcname=rel)
                added += 1
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {output_path} ({size_mb:.1f} MB, {added} files)")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build_bundle(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
